#ifndef KINEDYM_NATIVE_ROOTFIND_H
#define KINEDYM_NATIVE_ROOTFIND_H

#include "lsoda.h"

typedef int (*KinedymRootGuard)(
    double time, const double *state, void *user_data, double *value
);

/* Refine a bracket in LSODA's most recent accepted step using intdy.
 * The caller owns crossing detection, direction filtering, and reset logic.
 * Returns zero on success, negative on invalid input, interpolation failure,
 * guard failure, missing bracket, or allocation failure. */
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
);

#endif
