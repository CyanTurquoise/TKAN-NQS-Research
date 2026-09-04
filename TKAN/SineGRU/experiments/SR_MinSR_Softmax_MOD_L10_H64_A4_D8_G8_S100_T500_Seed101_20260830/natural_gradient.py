"""Matrix-free SR and sample-space MinSR for real-parameter complex NQS models."""

import tensorflow as tf


def flatten_jacobians(jacobians, sample_count):
    return tf.concat(
        [tf.reshape(jacobian, (sample_count, -1)) for jacobian in jacobians],
        axis=1,
    )


def log_derivative_jacobians(model, samples):
    variables = model.trainable_variables
    sample_count = tf.shape(samples)[0]
    with tf.GradientTape(persistent=True) as tape:
        log_probabilities, log_amplitudes = model.log_probsamps(
            samples,
            symmetrize=False,
            parity=False,
        )
        real_log_amplitudes = tf.math.real(log_amplitudes)
        imaginary_log_amplitudes = tf.math.imag(log_amplitudes)
    real_jacobians = tape.jacobian(
        real_log_amplitudes,
        variables,
        experimental_use_pfor=True,
    )
    imaginary_jacobians = tape.jacobian(
        imaginary_log_amplitudes,
        variables,
        experimental_use_pfor=True,
    )
    del tape
    return (
        flatten_jacobians(real_jacobians, sample_count),
        flatten_jacobians(imaginary_jacobians, sample_count),
        log_probabilities,
        log_amplitudes,
    )


def real_sr_system(real_jacobian, imaginary_jacobian, local_energies):
    sample_count = tf.cast(tf.shape(real_jacobian)[0], tf.float64)
    inverse_sqrt_samples = tf.math.rsqrt(sample_count)
    real_centered = real_jacobian - tf.reduce_mean(
        real_jacobian,
        axis=0,
        keepdims=True,
    )
    imaginary_centered = imaginary_jacobian - tf.reduce_mean(
        imaginary_jacobian,
        axis=0,
        keepdims=True,
    )
    derivative_matrix = tf.concat(
        (
            tf.cast(real_centered, tf.float64),
            tf.cast(imaginary_centered, tf.float64),
        ),
        axis=0,
    ) * inverse_sqrt_samples
    centered_energies = local_energies - tf.reduce_mean(local_energies)
    target = 2.0 * tf.concat(
        (
            tf.cast(tf.math.real(centered_energies), tf.float64),
            tf.cast(tf.math.imag(centered_energies), tf.float64),
        ),
        axis=0,
    ) * inverse_sqrt_samples
    return derivative_matrix, target


def sr_matvec(derivative_matrix, damping, vector):
    return (
        tf.linalg.matvec(
            derivative_matrix,
            tf.linalg.matvec(derivative_matrix, vector),
            transpose_a=True,
        )
        + damping * vector
    )


def conjugate_gradient_sr(
    derivative_matrix,
    target,
    damping,
    max_iterations,
    relative_tolerance,
):
    force = tf.linalg.matvec(derivative_matrix, target, transpose_a=True)
    solution = tf.zeros_like(force)
    residual = force
    search_direction = residual
    squared_residual = tf.tensordot(residual, residual, axes=1)
    initial_squared_residual = squared_residual
    iteration = tf.constant(0, tf.int32)

    def condition(
        iteration,
        solution,
        residual,
        search_direction,
        squared_residual,
    ):
        return tf.logical_and(
            iteration < max_iterations,
            squared_residual
            > relative_tolerance**2 * initial_squared_residual,
        )

    def body(
        iteration,
        solution,
        residual,
        search_direction,
        squared_residual,
    ):
        matrix_direction = sr_matvec(
            derivative_matrix,
            damping,
            search_direction,
        )
        alpha = squared_residual / tf.tensordot(
            search_direction,
            matrix_direction,
            axes=1,
        )
        new_solution = solution + alpha * search_direction
        new_residual = residual - alpha * matrix_direction
        new_squared_residual = tf.tensordot(
            new_residual,
            new_residual,
            axes=1,
        )
        beta = new_squared_residual / squared_residual
        new_search_direction = new_residual + beta * search_direction
        return (
            iteration + 1,
            new_solution,
            new_residual,
            new_search_direction,
            new_squared_residual,
        )

    (
        iteration,
        solution,
        residual,
        search_direction,
        squared_residual,
    ) = tf.while_loop(
        condition,
        body,
        (
            iteration,
            solution,
            residual,
            search_direction,
            squared_residual,
        ),
    )
    residual_norm = tf.sqrt(squared_residual)
    return solution, iteration, residual_norm, force


def minsr_solve(derivative_matrix, target, damping):
    sample_metric = tf.matmul(
        derivative_matrix,
        derivative_matrix,
        transpose_b=True,
    )
    damped_metric = sample_metric + damping * tf.eye(
        tf.shape(sample_metric)[0],
        dtype=tf.float64,
    )
    dual_solution = tf.linalg.solve(
        damped_metric,
        target[:, tf.newaxis],
    )[:, 0]
    solution = tf.linalg.matvec(
        derivative_matrix,
        dual_solution,
        transpose_a=True,
    )
    force = tf.linalg.matvec(derivative_matrix, target, transpose_a=True)
    residual = sr_matvec(derivative_matrix, damping, solution) - force
    residual_norm = tf.linalg.norm(residual)
    return solution, tf.constant(1, tf.int32), residual_norm, force


def assign_parameter_update(variables, flat_update):
    sizes = [int(tf.size(variable)) for variable in variables]
    pieces = tf.split(flat_update, sizes)
    for variable, piece in zip(variables, pieces):
        variable.assign_sub(
            tf.cast(tf.reshape(piece, variable.shape), variable.dtype)
        )


def make_natural_gradient_step(
    model,
    hamiltonian,
    method,
    samples_per_step,
    learning_rate,
    damping,
    cg_max_iterations,
    cg_relative_tolerance,
):
    variables = model.trainable_variables

    @tf.function
    def train_step():
        samples = model.sample(samples_per_step)
        (
            real_jacobian,
            imaginary_jacobian,
            log_probabilities,
            log_amplitudes,
        ) = log_derivative_jacobians(model, samples)
        local_energies = tf.stop_gradient(
            hamiltonian(model, samples, log_amplitudes)
        )
        derivative_matrix, target = real_sr_system(
            real_jacobian,
            imaginary_jacobian,
            local_energies,
        )
        if method == "sr":
            direction, iterations, residual_norm, force = (
                conjugate_gradient_sr(
                    derivative_matrix,
                    target,
                    tf.cast(damping, tf.float64),
                    cg_max_iterations,
                    tf.cast(cg_relative_tolerance, tf.float64),
                )
            )
        else:
            direction, iterations, residual_norm, force = minsr_solve(
                derivative_matrix,
                target,
                tf.cast(damping, tf.float64),
            )
        update = tf.cast(learning_rate, tf.float64) * direction
        assign_parameter_update(variables, update)
        real_energies = tf.math.real(local_energies)
        imaginary_energies = tf.math.imag(local_energies)
        return (
            tf.reduce_mean(real_energies),
            tf.math.reduce_std(real_energies),
            tf.reduce_mean(imaginary_energies),
            tf.reduce_mean(log_probabilities),
            tf.linalg.norm(force),
            tf.linalg.norm(direction),
            tf.linalg.norm(update),
            tf.linalg.norm(tf.linalg.matvec(derivative_matrix, update)),
            iterations,
            residual_norm,
        )

    return train_step
