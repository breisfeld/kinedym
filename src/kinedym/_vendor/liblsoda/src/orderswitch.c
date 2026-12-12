#include "lsoda.h"
#include "common.h"
#include "lsoda_internal.h"
#include <math.h>
#include "blas.h"

/* rh is an output. pdh is an output and only for meth=1*/
int orderswitch(struct lsoda_context_t * ctx, double rhup, double dsm, double *rh, int kflag, int maxord)

/*
   Regardless of the success or failure of the step, factors
   rhdn, rhsm, and rhup are computed, by which _C(h) could be multiplied
   at order _C(nq) - 1, order _C(nq), or order _C(nq) + 1, respectively.
   In the case of a failure, rhup = 0. to avoid an order increase.
   The largest of these is determined and the new order chosen
   accordingly.  If the order is to be increased, we compute one
   additional scaled derivative.

   orderflag = 0  : no change in _C(h) or _C(nq),
               1  : change in _C(h) but not _C(nq),
               2  : change in both _C(h) and _C(nq).
*/

{
	int             newq, i;
	double          exsm, rhdn, rhsm, ddn, exdn, r;
	double pdh = 0.;
	const int neq = ctx->neq;
	const int current_order = _C(nq);
	const int method = _C(meth);
	if (maxord < 1 || maxord > 12 || current_order < 1 || current_order > maxord
		|| (method != 1 && method != 2) || !isfinite(dsm) || dsm < 0.
		|| !isfinite(rhup) || rhup < 0.)
		return -1;
	if (current_order == maxord)
		rhup = 0.;
	exsm = 1. / (double) (current_order + 1);
	rhsm = 1. / (1.2 * pow(dsm, exsm) + 0.0000012);

	rhdn = 0.;
	if (current_order != 1) {
		ddn = vmnorm(neq, _C(yh)[current_order + 1], _C(ewt)) / _C(tesco)[current_order][1];
		exdn = 1. / (double) current_order;
		rhdn = 1. / (1.3 * pow(ddn, exdn) + 0.0000013);
	}
/*
   If _C(meth) = 1, limit rh accordinfg to the stability region also.
*/
	if (method == 1) {
		pdh = max(fabs(_C(h)) * _C(pdlast), 0.000001);
		if (current_order < maxord)
			rhup = min(rhup, sm1[current_order + 1] / pdh);
		rhsm = min(rhsm, sm1[current_order] / pdh);
		if (current_order > 1)
			rhdn = min(rhdn, sm1[current_order - 1] / pdh);
		_C(pdest) = 0.;
	}
	if (rhsm >= rhup) {
		if (rhsm >= rhdn) {
			newq = current_order;
			*rh = rhsm;
		} else {
			newq = current_order - 1;
			*rh = rhdn;
			if (kflag < 0 && *rh > 1.)
				*rh = 1.;
		}
	} else {
		if (rhup <= rhdn) {
			newq = current_order - 1;
			*rh = rhdn;
			if (kflag < 0 && *rh > 1.)
				*rh = 1.;
		} else {
			*rh = rhup;
			if (*rh >= 1.1) {
				r = _C(el)[current_order + 1] / (double) (current_order + 1);
				_C(nq) = current_order + 1;
				for (i = 1; i <= neq; i++)
					_C(yh)[_C(nq) + 1][i] = _C(acor)[i] * r;
				return 2;
			} else {
				_C(ialth) = 3;
				return 0;
			}
		}
	}
	if (newq < 1 || newq > maxord)
		return -1;
/*
   If _C(meth) = 1 and _C(h) is restricted by stability, bypass 10 percent test.
*/
	if (method == 1) {
		if ((*rh * pdh * 1.00001) < sm1[newq])
			if (kflag == 0 && *rh < 1.1) {
				_C(ialth) = 3;
				return 0;
			}
	} else {
		if (kflag == 0 && *rh < 1.1) {
			_C(ialth) = 3;
			return 0 ;
		}
	}
	if (kflag <= -2)
		*rh = min(*rh, 0.2);
/*
   If there is a change of order, reset _C(nq), (_C(nq) + 1), and the coefficients.
   In any case _C(h) is reset according to rh and the _C(yh) array is rescaled.
   Then exit or redo the step.
*/
	if (newq == current_order) {
		return 1;
	}
	_C(nq) = newq;
	return 2;
}				/* end orderswitch   */


