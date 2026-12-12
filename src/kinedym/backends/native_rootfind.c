#include "native_rootfind.h"

#include <math.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>

#include "lsoda_internal.h"
#include "common.h"

static int evaluate_guard(
    struct lsoda_context_t *solver,
    double time,
    int state_count,
    KinedymRootGuard guard,
    void *user_data,
    double *interpolated,
    double *physical,
    double *value
) {
    if (intdy(solver, time, 0, interpolated) != 0) return -2;
    for (int index = 0; index < state_count; index++) {
        physical[index] = interpolated[index + 1];
    }
    if (guard(time, physical, user_data, value) != 0 || !isfinite(*value)) {
        return -3;
    }
    return 0;
}

int kinedym_refine_root_in_step(
    struct lsoda_context_t *solver,
    double left_time,
    double right_time,
    int state_count,
    KinedymRootGuard guard,
    void *user_data,
    double time_tolerance,
    double *root_time,
    double *root_state
) {
    if (solver == NULL || solver->neq != state_count || state_count <= 0
        || guard == NULL || root_time == NULL || root_state == NULL
        || !isfinite(left_time) || !isfinite(right_time)
        || left_time >= right_time || !isfinite(time_tolerance)
        || time_tolerance <= 0.0) return -1;
    if (solver->common == NULL) return -1;

    /* itask=5 may report tcrit when its internal tn differs by roundoff.
     * intdy only accepts the interval [tn-hu, tn], so clamp those endpoint
     * aliases before evaluating the accepted-step interpolant. */
    double step_end = solver->common->tn;
    double step_start = step_end - solver->common->hu;
    double endpoint_slop = 128.0 * DBL_EPSILON *
        (1.0 + fabs(step_end) + fabs(solver->common->hu));
    if (left_time < step_start && step_start - left_time <= endpoint_slop)
        left_time = step_start;
    if (right_time > step_end && right_time - step_end <= endpoint_slop)
        right_time = step_end;
    if (left_time < step_start || right_time > step_end
        || left_time >= right_time) return -1;

    size_t count = (size_t)state_count;
    if (count > (SIZE_MAX / sizeof(double) - 1) / 2) return -1;
    double *buffer = malloc((2 * count + 1) * sizeof(double));
    if (buffer == NULL) return -5;
    double *interpolated = buffer;
    double *physical = buffer + count + 1;
    double left_value;
    double right_value;
    int status = evaluate_guard(
        solver, left_time, state_count, guard, user_data,
        interpolated, physical, &left_value
    );
    if (status != 0) goto done;
    status = evaluate_guard(
        solver, right_time, state_count, guard, user_data,
        interpolated, physical, &right_value
    );
    if (status != 0) goto done;
    if ((left_value > 0.0 && right_value > 0.0)
        || (left_value < 0.0 && right_value < 0.0)) {
        status = -4;
        goto done;
    }

    for (int iteration = 0;
        iteration < 80 && right_time - left_time > time_tolerance;
        iteration++) {
        double middle = left_time + 0.5 * (right_time - left_time);
        if (middle <= left_time || middle >= right_time) break;
        double middle_value;
        status = evaluate_guard(
            solver, middle, state_count, guard, user_data,
            interpolated, physical, &middle_value
        );
        if (status != 0) goto done;
        if (middle_value == 0.0) {
            left_time = middle;
            right_time = middle;
            break;
        }
        if ((left_value > 0.0 && middle_value > 0.0)
            || (left_value < 0.0 && middle_value < 0.0)) {
            left_time = middle;
            left_value = middle_value;
        } else {
            right_time = middle;
        }
    }
    double located_time = left_time + 0.5 * (right_time - left_time);
    double located_value;
    status = evaluate_guard(
        solver, located_time, state_count, guard, user_data,
        interpolated, physical, &located_value
    );
    if (status != 0) goto done;
    *root_time = located_time;
    for (int index = 0; index < state_count; index++) {
        root_state[index] = physical[index];
    }

done:
    free(buffer);
    return status;
}
