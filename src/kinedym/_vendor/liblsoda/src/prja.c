#include <stdio.h>
#include <math.h>
#include <stdint.h>
#include "lsoda.h"
#include "blas.h"
#include "common.h"
#include "lsoda_internal.h"

int prja(struct lsoda_context_t * ctx, double *y)
{
	int             i, ier, j;
	double          fac, hl0, r, r0, yj;
	const int neq = ctx->neq;
/*
   prja is called by stoda to compute and process the matrix
   P = I - _C(h) * _C(el)[1] * J, where J is an approximation to the Jacobian.
   J is computed by finite differences unless a Jacobian callback is installed.
   A positive sensitivity_block_size applies the callback to repeated blocks;
   otherwise the callback supplies the full state Jacobian.
   J, scaled by -_C(h) * _C(el)[1], is stored in _C(wm).  Then the norm of J ( the
   matrix norm consistent with the weihted max-norm on vectors given
   by vmnorm ) is computed, and J is overwritten by P.  P is then
   subjected to LU decomposition in preparation for later solution
   of linear systems with p as coefficient matrix.  This is done
   by defa if _C(miter) = 2, and by dgbfa if _C(miter) = 5.
*/
	_C(nje)++;
	hl0 = _C(h) * _C(el)[1];
/*
   If _C(miter) = 2, make neq calls to f to approximate J.
*/
	if (_C(miter) != 2) {
		fprintf(stderr, "[prja] _C(miter) != 2\n");
		return 0;
	}
	if (ctx->jacobian != NULL || ctx->sensitivity_block_size > 0) {
		const int n = ctx->sensitivity_block_size > 0 ?
			ctx->sensitivity_block_size : neq;
		const int blocks = neq / n;
		double *jacobian;
		double norm = 0.;
		if (ctx->jacobian == NULL || neq % n != 0 ||
			(size_t)n > SIZE_MAX / sizeof(double) / (size_t)n)
			return 0;
		jacobian = malloc((size_t)n * (size_t)n * sizeof(double));
		if (jacobian == NULL)
			return 0;
		if ((*ctx->jacobian)(_C(tn), y + 1, jacobian, ctx->data) != 0) {
			free(jacobian);
			return 0;
		}
		for (i = 1; i <= n; i++) {
			for (j = 1; j <= n; j++) {
				double value = jacobian[(i - 1) * n + j - 1];
				if (!isfinite(value)) {
					free(jacobian);
					return 0;
				}
				_C(wm)[i][j] = -hl0 * value;
			}
		}
		free(jacobian);
		for (int block = 0; block < blocks; block++) {
			const int offset = block * n;
			for (i = 1; i <= n; i++) {
				double row_sum = 0.;
				for (j = 1; j <= n; j++)
					row_sum += fabs(_C(wm)[i][j]) /
						_C(ewt)[offset + j];
				norm = fmax(norm, row_sum * _C(ewt)[offset + i]);
			}
		}
		_C(pdnorm) = norm / fabs(hl0);
		for (i = 1; i <= n; i++)
			_C(wm)[i][i] += 1.;
		dgefa(_C(wm), n, _C(ipvt), &ier);
		return ier == 0;
	}
	if (_C(miter) == 2) {
		fac = vmnorm(neq, _C(savf), _C(ewt));
		r0 = 1000. * fabs(_C(h)) * ETA * ((double) neq) * fac;
		if (r0 == 0.)
			r0 = 1.;
		for (j = 1; j <= neq; j++) {
			yj = y[j];
			r = fmax(SQRTETA * fabs(yj), r0 / _C(ewt)[j]);
			y[j] += r;
			fac = -hl0 / r;
			if (lsoda_eval_rhs(ctx, _C(tn), y + 1, _C(acor) + 1) != 0) {
				y[j] = yj;
				return -1;
			}
			for (i = 1; i <= neq; i++)
				_C(wm)[i][j] = (_C(acor)[i] - _C(savf)[i]) * fac;
			y[j] = yj;
		}
/*
   Compute norm of Jacobian.
*/
		_C(pdnorm) = fnorm(neq, _C(wm), _C(ewt)) / fabs(hl0);
/*
   Add identity matrix.
*/
		for (i = 1; i <= neq; i++)
			_C(wm)[i][i] += 1.;
/*
   Do LU decomposition on P.
*/
		dgefa(_C(wm), neq, _C(ipvt), &ier);
		if (ier != 0)
		return 0;
	}
	return 1;
}				/* end prja   */
