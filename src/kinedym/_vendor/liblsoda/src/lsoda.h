#ifndef _LSODA_H_
#define _LSODA_H_
#include <stdlib.h>
/* ************************************
 * 
 */
struct lsoda_opt_t {
	int ixpr;
	int mxstep;
	int mxhnil;
	int mxordn;
	int mxords;
	double tcrit;
	double h0;
	double hmax;
	double hmin;
	double hmxi;
	int itask;
	double *rtol;
	double *atol;
};

typedef int (*_lsoda_f) (double, double *, double *, void *);
typedef int (*_lsoda_jacobian) (double, double *, double *, void *);

struct lsoda_context_t;
typedef int (*_lsoda_step_observer) (const struct lsoda_context_t *, void *);
#define LSODA_STEP_OBSERVER_FAILURE (-7)
#define LSODA_RHS_FAILURE (-8)

struct lsoda_context_t {
	_lsoda_f function;
	_lsoda_jacobian jacobian;
	void * data;
	int neq;
	int sensitivity_block_size;
	int state;
	char * error;
/* private for lsoda */
	struct lsoda_common_t * common;
	struct lsoda_opt_t * opt;
	/* Optional observer of the accepted Nordsieck history, before the next step. */
	_lsoda_step_observer step_observer;
	void * step_observer_data;
};

int lsoda_prepare(struct lsoda_context_t * ctx, struct lsoda_opt_t * opt);
void lsoda_reset(struct lsoda_context_t * ctx);
int lsoda(struct lsoda_context_t * ctx, double *y, double *t, double tout);
void lsoda_free(struct lsoda_context_t * ctx);
void lsoda_free_opt(struct lsoda_opt_t * opt);

struct lsoda_context_t * lsoda_create_ctx();
struct lsoda_opt_t * lsoda_create_opt();


#endif
