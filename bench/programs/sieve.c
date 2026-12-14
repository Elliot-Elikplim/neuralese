#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
int main(void) {
    long n = 5000000; bool *f = malloc(n + 1);
    for (long i = 0; i <= n; i++) f[i] = true;
    f[0] = f[1] = false;
    for (long i = 2; i * i <= n; i++) if (f[i]) for (long j = i * i; j <= n; j += i) f[j] = false;
    long c = 0; for (long i = 0; i <= n; i++) c += f[i];
    printf("%ld\n", c); free(f); return 0;
}
