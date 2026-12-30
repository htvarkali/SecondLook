/* Reference-sized, full-batch sigmoid GD. Double precision, input weights
   grouped by hidden unit (bias last), then output weights and output bias. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

static double sigmoid(double z) {
    if (z > 500) z = 500;
    if (z < -500) z = -500;
    return 1.0 / (1.0 + exp(-z));
}

/* Update p in place. Keep the first solution or the last budgeted iterate. */
int first_hit(double *p, int32_t *hit, int count, int d, int m,
              int deadline, double rate, double target) {
    if (d < 2 || d > 3 || m < 2 || m > 4 || count < 0 || deadline < 0) return 1;
    const int n = 1 << d, v = m*(d+1), width = v+m+1;
    int x[8][3], y[8] = {0};
    for (int i=0; i<n; ++i) {
        for (int k=0; k<d; ++k) {
            x[i][k] = (i >> (d-1-k)) & 1;
            y[i] ^= x[i][k];
        }
    }
    for (int s=0; s<count; ++s, p+=width) {
        hit[s] = 1000000000;
        for (int t=0; t<=deadline; ++t) {
            double grad[21] = {0}, loss = 0;
            for (int i=0; i<n; ++i) {
                double h[4], z = p[v+m];
                for (int j=0; j<m; ++j) {
                    const double *w = p+j*(d+1);
                    double a = w[d];
                    for (int k=0; k<d; ++k) a += w[k]*x[i][k];
                    h[j] = sigmoid(a);
                    z += h[j]*p[v+j];
                }
                const double o = sigmoid(z), e = o-y[i], delta = (2.0/n)*e*o*(1-o);
                loss += e*e;
                grad[v+m] += delta;
                for (int j=0; j<m; ++j) {
                    const double back = delta*p[v+j]*h[j]*(1-h[j]);
                    double *g = grad+j*(d+1);
                    for (int k=0; k<d; ++k) g[k] += back*x[i][k];
                    g[d] += back;
                    grad[v+j] += delta*h[j];
                }
            }
            if (!isfinite(loss)) return 2;
            if (loss/n < target) { hit[s]=t; break; }
            if (t < deadline)
                for (int k=0; k<width; ++k) p[k] -= rate*grad[k];
        }
    }
    return 0;
}
