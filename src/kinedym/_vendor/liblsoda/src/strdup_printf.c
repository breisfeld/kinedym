#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include "lsoda.h"
#include "lsoda_internal.h"
char * _strdup_printf(const char * fmt, ...) {
	va_list va;
	va_start(va, fmt);
	int s = vsnprintf(NULL, 0, fmt, va);
	va_end(va);
	if (s < 0) return NULL;
	size_t size = (size_t)s + 1;
	char * rt = malloc(size);
	if (rt == NULL) return NULL;
	va_start(va, fmt);
	vsnprintf(rt, size, fmt, va);
	va_end(va);
	return rt;
}
