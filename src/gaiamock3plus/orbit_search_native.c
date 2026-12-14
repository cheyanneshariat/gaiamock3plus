/*
 * gaiamock3+ variable projection. Included by kepler_solve_astrometry.c
 * to reuse its Kepler solver and keep the original single-library build.
 *
 * The caller supplies an orthonormal basis for any weighted fixed design.
 * Orbit columns are projected away from that basis and solved by QR. A
 * small or badly conditioned pivot asks the caller to use its SVD solver.
 */

#define GM3_MAX_ORBITS 2
#define GM3_MAX_COLS 12
#define GM3_MAX_COORDS 6
#define GM3_AL 1
#define GM3_RV 2

int gm3_orbit_backend_version(void)
{
    return 1;
}

typedef struct {
    int n, n_al, n_fixed, n_orbits, n_cols, n_coords;
    const int *mode;
    const double *q_fixed, *y, *rows, *geometry;
    double *buffer, *q_orbit, *residual, *derivatives, *jacobian, *phase_cache;
    double r[GM3_MAX_COLS][GM3_MAX_COLS], beta[GM3_MAX_COLS];
    double chi2;
} GM3Projection;

static int gm3_init(GM3Projection *w, int n_al, int n_rv, int n_fixed,
                    int n_orbits, const int *mode, const double *q_fixed,
                    const double *y, const double *rows, const double *geometry,
                    int with_jacobian)
{
    if (n_al < 0 || n_rv < 0 || n_fixed < 0 || n_orbits < 1 || n_orbits > GM3_MAX_ORBITS)
        return 0;
    int cols = 0;
    for (int o = 0; o < n_orbits; o++) {
        if (mode[o] < GM3_AL || mode[o] > (GM3_AL | GM3_RV) ||
            ((mode[o] & GM3_AL) && !n_al) || ((mode[o] & GM3_RV) && !n_rv))
            return 0;
        int coupled = geometry && isfinite(geometry[3 * o]);
        cols += (mode[o] & GM3_AL ? (coupled ? 2 : 4) : 0) +
                (mode[o] & GM3_RV ? (coupled ? 1 : 2) : 0);
    }
    int n = n_al + n_rv;
    if (n <= n_fixed + cols) return 0;
    int n_coords = geometry ? 5 : 3;
    size_t vectors = (size_t)(cols + 1 + (with_jacobian ? n_coords * (cols + n_orbits) + 2 * n_orbits : 0));
    double *memory = malloc((size_t)n * vectors * sizeof(double));
    if (!memory) return 0;
    *w = (GM3Projection){
        .n = n, .n_al = n_al, .n_fixed = n_fixed, .n_orbits = n_orbits, .n_cols = cols,
        .n_coords = n_coords,
        .mode = mode, .q_fixed = q_fixed, .y = y, .rows = rows, .geometry = geometry,
        .buffer = memory,
        .q_orbit = memory, .residual = memory + (size_t)cols * n,
    };
    if (with_jacobian) {
        w->derivatives = w->residual + n;
        w->jacobian = w->derivatives + (size_t)n_coords * cols * n;
        w->phase_cache = w->jacobian + (size_t)n_coords * n_orbits * n;
    }
    return 1;
}

static void gm3_axpy(double *y, const double *x, double scale, int n)
{
    for (int j = 0; j < n; j++) y[j] += scale * x[j];
}

static void gm3_remove(double *v, const double *q, int n_cols, int n)
{
    for (int k = 0; k < n_cols; k++) {
        const double *column = q + (size_t)k * n;
        gm3_axpy(v, column, -ws_dot(column, v, n), n);
    }
}

/*
 * Use q = (log P, h, k), h = e cos(phi), k = e sin(phi). Rotate
 * the two orbit bases by phi before fitting their linear coefficients.
 * The eccentric longitude F = E + phi obeys
 * F - h sin(F) + k cos(F) = mean longitude. This gives well-defined
 * derivatives through e=0, where the periastron angle itself is undefined.
 */
static int gm3_columns(GM3Projection *w, int orbit, int start, const double *q, int jac, int reuse)
{
    const int n = w->n, n_al = w->n_al, n_coords = w->n_coords;
    const int al = w->mode[orbit] & GM3_AL, rv = w->mode[orbit] & GM3_RV;
    const int coupled = w->geometry && isfinite(w->geometry[3 * orbit]);
    const int n_sky = al ? (coupled ? 2 : 4) : 0;
    const int count = n_sky + (rv ? (coupled ? 1 : 2) : 0);
    double h = q[1], k = q[2], ecc = hypot(h, k), inv_p = exp(-q[0]);
    if (!(ecc <= .99) || !isfinite(inv_p) || !(inv_p > 0.0)) return 0;
    const double root = sqrt(1.0 - ecc * ecc), scale = 1.0 / (1.0 + root);
    const double phi = atan2(k, h);
    double phase = w->geometry ? w->geometry[3 * orbit + 2] : phi;
    double cp = cos(phase), sp = sin(phase);
    double ci = 0., ca = 0., sa = 0.;
    if (coupled) {
        ci = w->geometry[3 * orbit];
        /* The original phase remains observable in a circular RV model. */
        double angle = w->geometry[3 * orbit + 1] - w->geometry[3 * orbit + 2];
        ca = cos(angle);
        sa = sin(angle);
    }
    double co = 1.0, si = 0.0;
    KeplerOrvaraTable kepler;
    if (ecc > 0.0 && !reuse) {
        co = h / ecc;
        si = k / ecc;
        kepler_orvara_table(&kepler, ecc);
    }
    double *columns = w->q_orbit + (size_t)start * n;
    double *derivative = jac ? w->derivatives + (size_t)n_coords * start * n : NULL;
    double *cached_phase = w->phase_cache ? w->phase_cache + 2 * (size_t)orbit * n : NULL;
    if (al && n_al < n) {
        if (!reuse) {
            for (int c = 0; c < n_sky; c++)
                memset(columns + (size_t)c * n + n_al, 0, (size_t)(n - n_al) * sizeof(double));
        }
        if (jac) for (int c = 0; c < n_sky * n_coords; c++)
            memset(derivative + (size_t)c * n + n_al, 0, (size_t)(n - n_al) * sizeof(double));
    }
    if (rv && n_al) {
        if (!reuse) {
            for (int c = n_sky; c < count; c++)
                memset(columns + (size_t)c * n, 0, (size_t)n_al * sizeof(double));
        }
        if (jac) for (int c = n_coords * n_sky; c < n_coords * count; c++)
            memset(derivative + (size_t)c * n, 0, (size_t)n_al * sizeof(double));
    }

    for (int j = al ? 0 : n_al; j < (rv ? n : n_al); j++) {
        double longitude = w->rows[j] * inv_p;
        double cf, sf;
        if (reuse) {
            cf = cached_phase[j];
            sf = cached_phase[n + j];
        } else if (ecc == 0.0) {
            cf = cos(longitude);
            sf = sin(longitude);
        } else {
            double ce, se;
            kepler_cos_sin_orvara(&kepler, longitude - phi, &ce, &se);
            cf = ce * co - se * si;
            sf = se * co + ce * si;
        }
        if (!reuse && cached_phase) {
            cached_phase[j] = cf;
            cached_phase[n + j] = sf;
        }
        double d = 1.0 - h * cf - k * sf, sine = h * sf - k * cf;
        double x = cf - h + k * scale * sine;
        double y = sf - k - h * scale * sine;
        int sky_row = j < n_al;
        double weight[] = {w->rows[n + j], w->rows[2 * (size_t)n + j]};
        double value[] = {x, y};
        int first = sky_row ? 0 : n_sky;
        int n_weights = sky_row ? 2 : 1;
        if (!sky_row) {
            weight[0] = w->rows[3 * (size_t)n + j];
            value[0] = x / d + h;
            value[1] = y / d + k;
        }
        if (!reuse) {
            if (coupled) {
                if (sky_row) {
                    double u = x * ca - y * sa, v = ci * (x * sa + y * ca);
                    columns[j] = weight[0] * u + weight[1] * v;
                    columns[n + j] = weight[1] * u - weight[0] * v;
                } else {
                    columns[(size_t)n_sky * n + j] = weight[0] * (value[0] * ca - value[1] * sa);
                }
            } else {
                for (int axis = 0; axis < 2; axis++)
                    for (int m = 0; m < n_weights; m++)
                        columns[(size_t)(first + axis * n_weights + m) * n + j] = weight[m] * value[axis];
            }
        }
        if (!jac) continue;
        for (int p = 0; p < n_coords; p++) {
            /* Coupled refinement uses log P, e, phi, cos(i), and argument. */
            double dh = p == 1, dk = p == 2;
            if (w->geometry) {
                dh = p == 1 ? cp : p == 2 ? -k : 0.0;
                dk = p == 1 ? sp : p == 2 ? h : 0.0;
            }
            double df = ((p == 0 ? -longitude : 0.0) + dh * sf - dk * cf) / d;
            double ds = dh * sf - dk * cf + (1.0 - d) * df;
            double dscale = scale * scale * (h * dh + k * dk) / root;
            double shared = scale * ds + dscale * sine;
            double dx = -sf * df - dh + dk * scale * sine + k * shared;
            double dy = cf * df - dk - dh * scale * sine - h * shared;
            if (!sky_row) {
                double dd = -dh * cf - dk * sf + sine * df;
                dx = (dx - x * dd / d) / d + dh;
                dy = (dy - y * dd / d) / d + dk;
            }
            if (coupled) {
                double da = (p == 4) - (p == 2);
                double du = dx * ca - dy * sa - (value[0] * sa + value[1] * ca) * da;
                if (sky_row) {
                    double dv = ci * (dx * sa + dy * ca + (x * ca - y * sa) * da) +
                                (p == 3 ? x * sa + y * ca : 0.0);
                    derivative[(size_t)p * n + j] = weight[0] * du + weight[1] * dv;
                    derivative[(size_t)(n_coords + p) * n + j] = weight[1] * du - weight[0] * dv;
                } else {
                    derivative[(size_t)(n_coords * n_sky + p) * n + j] = weight[0] * du;
                }
                continue;
            }
            double delta[] = {dx, dy};
            for (int axis = 0; axis < 2; axis++)
                for (int m = 0; m < n_weights; m++) {
                    int column = first + axis * n_weights + m;
                    derivative[(size_t)(n_coords * column + p) * n + j] = weight[m] * delta[axis];
                }
        }
    }
    return count;
}

static double gm3_linear_profile(GM3Projection *w)
{
    const int n = w->n, m = w->n_cols;
    memcpy(w->residual, w->y, (size_t)n * sizeof(double));
    for (int c = 0; c < m; c++) {
        double *v = w->q_orbit + (size_t)c * n;
        double scale = sqrt(ws_dot(v, v, n));
        gm3_remove(v, w->q_fixed, w->n_fixed, n);
        for (int p = 0; p < c; p++) {
            const double *basis = w->q_orbit + (size_t)p * n;
            w->r[p][c] = ws_dot(basis, v, n);
            gm3_axpy(v, basis, -w->r[p][c], n);
        }
        double norm = sqrt(ws_dot(v, v, n));
        if (!isfinite(norm) || !(norm > 1e-5 * scale)) return NAN;
        if (norm < .5 * scale) {
            /* Reorthogonalize if the first pass removed much of the column. */
            gm3_remove(v, w->q_fixed, w->n_fixed, n);
            for (int p = 0; p < c; p++) {
                const double *basis = w->q_orbit + (size_t)p * n;
                double correction = ws_dot(basis, v, n);
                w->r[p][c] += correction;
                gm3_axpy(v, basis, -correction, n);
            }
            norm = sqrt(ws_dot(v, v, n));
            if (!(norm > 1e-5 * scale)) return NAN;
        }
        w->r[c][c] = norm;
        double inv_norm = 1.0 / norm;
        for (int j = 0; j < n; j++) v[j] *= inv_norm;
        w->beta[c] = ws_dot(w->residual, v, n);
        gm3_axpy(w->residual, v, -w->beta[c], n);
    }
    return ws_dot(w->residual, w->residual, n);
}

static double gm3_evaluate(GM3Projection *w, const double *elements, int jac, int reuse)
{
    const int n = w->n, m = w->n_cols;
    int widths[GM3_MAX_ORBITS], first = 0;
    for (int o = 0; o < w->n_orbits; o++) {
        widths[o] = gm3_columns(w, o, first, elements + 3 * o, jac, reuse);
        if (!widths[o]) return NAN;
        first += widths[o];
    }
    if (!reuse) w->chi2 = gm3_linear_profile(w);
    if (!jac || !isfinite(w->chi2)) return w->chi2;
    for (int c = m - 1; c >= 0; c--) {
        double v = w->beta[c];
        for (int d = c + 1; d < m; d++) v -= w->r[c][d] * w->beta[d];
        w->beta[c] = v / w->r[c][c];
    }
    /*
     * d(residual) = -P_perp (dB) beta - Q_orbit R^(-T) (dB)^T residual.
     * Project away both the fixed and the fitted orbit columns.
     */
    first = 0;
    for (int o = 0; o < w->n_orbits; o++) {
        for (int p = 0; p < w->n_coords; p++) {
            double *column = w->jacobian + (size_t)(w->n_coords * o + p) * n;
            double dr[GM3_MAX_COLS] = {0};
            memset(column, 0, (size_t)n * sizeof(double));
            for (int c = first; c < first + widths[o]; c++) {
                const double *db = w->derivatives + (size_t)(w->n_coords * c + p) * n;
                gm3_axpy(column, db, -w->beta[c], n);
                dr[c] = ws_dot(db, w->residual, n);
            }
            gm3_remove(column, w->q_fixed, w->n_fixed, n);
            gm3_remove(column, w->q_orbit, m, n);
            for (int c = 0; c < m; c++) {
                for (int d = 0; d < c; d++) dr[c] -= w->r[d][c] * dr[d];
                dr[c] /= w->r[c][c];
                gm3_axpy(column, w->q_orbit + (size_t)c * n, -dr[c], n);
            }
        }
        first += widths[o];
    }
    return w->chi2;
}

int gm3_orbit_profile(int n_al, int n_rv, int n_fixed, int n_orbits, const int *mode,
                      const double *q_fixed, const double *y, const double *rows,
                      const double *elements, const double *geometry,
                      double *chi2, double *residual, double *jacobian)
{
    GM3Projection w;
    if (!gm3_init(&w, n_al, n_rv, n_fixed, n_orbits, mode, q_fixed, y, rows, geometry,
                  jacobian != NULL))
        return 0;
    *chi2 = gm3_evaluate(&w, elements, jacobian != NULL, 0);
    int good = isfinite(*chi2);
    if (good && residual) memcpy(residual, w.residual, (size_t)w.n * sizeof(double));
    if (good && jacobian)
        memcpy(jacobian, w.jacobian, (size_t)w.n_coords * n_orbits * w.n * sizeof(double));
    free(w.buffer);
    return good;
}

int gm3_orbit_grid(int n_al, int n_rv, int n_fixed, int mode, const double *q_fixed,
                   const double *y, const double *rows, int n_periods,
                   const double *periods, double *scores)
{
    GM3Projection w;
    if (!gm3_init(&w, n_al, n_rv, n_fixed, 1, &mode, q_fixed, y, rows, NULL, 0)) return 0;
    for (int j = 0; j < n_periods; j++) {
        double q[] = {log(periods[j]), 0.0, 0.0};
        scores[j] = gm3_evaluate(&w, q, 0, 0);
    }
    free(w.buffer);
    return 1;
}

/* Solve a positive definite, damped system of at most six coordinates. */
static int gm3_lm_step(int n, double a[GM3_MAX_COORDS][GM3_MAX_COORDS],
                       const double *gradient, const int *free_coord,
                       double damping, double *step)
{
    double chol[GM3_MAX_COORDS][GM3_MAX_COORDS] = {{0}};
    for (int i = 0; i < n; i++) {
        step[i] = free_coord[i] ? -gradient[i] : 0.0;
        for (int j = 0; j <= i; j++) {
            double v = free_coord[i] && free_coord[j] ? a[i][j] : 0.0;
            if (i == j) v += free_coord[i] ? damping * (a[i][i] + 1e-12) : 1.0;
            for (int k = 0; k < j; k++) v -= chol[i][k] * chol[j][k];
            if (i == j && (!(v > 0.0) || !isfinite(v))) return 0;
            chol[i][j] = i == j ? sqrt(v) : v / chol[j][j];
        }
        for (int j = 0; j < i; j++) step[i] -= chol[i][j] * step[j];
        step[i] /= chol[i][i];
    }
    for (int i = n - 1; i >= 0; i--) {
        for (int j = i + 1; j < n; j++) step[i] -= chol[j][i] * step[j];
        step[i] /= chol[i][i];
    }
    return 1;
}

static void gm3_clip(double *q, double lo, double hi, double e_max)
{
    q[0] = fmax(lo, fmin(hi, q[0]));
    double ecc = hypot(q[1], q[2]);
    if (ecc > e_max) {
        q[1] *= e_max / ecc;
        q[2] *= e_max / ecc;
    }
}

int gm3_orbit_refine(int n_al, int n_rv, int n_fixed, int n_orbits, const int *mode,
                     const double *q_fixed, const double *y, const double *rows,
                     double *elements, const double *lo, const double *hi,
                     double e_max, int max_evaluations, double *chi2, int *evaluations)
{
    GM3Projection w;
    *evaluations = 0;
    if (!gm3_init(&w, n_al, n_rv, n_fixed, n_orbits, mode, q_fixed, y, rows, NULL, 1)) return 0;
    for (int o = 0; o < n_orbits; o++) gm3_clip(elements + 3 * o, lo[o], hi[o], e_max);
    double damping = 1e-3;
    int count = 3 * n_orbits, converged = 0, reuse = 0;
    while (*evaluations < max_evaluations) {
        /* The accepted cost-only trial left its orbital phases, joint QR
           factors, and residuals in the workspace. Build only derivatives. */
        double loss = gm3_evaluate(&w, elements, 1, reuse);
        (*evaluations)++;
        *chi2 = loss;
        if (!isfinite(loss)) break;

        double normal[GM3_MAX_COORDS][GM3_MAX_COORDS], gradient[GM3_MAX_COORDS];
        int movable[GM3_MAX_COORDS];
        int radial[GM3_MAX_ORBITS] = {0};
        for (int o = 0; o < n_orbits; o++) {
            int p = 3 * o;
            double h = elements[p + 1], k = elements[p + 2];
            if (hypot(h, k) < e_max * (1.0 - 1e-12)) continue;
            double *jh = w.jacobian + (size_t)(p + 1) * w.n;
            double *jk = jh + w.n;
            if (h * ws_dot(jh, w.residual, w.n) + k * ws_dot(jk, w.residual, w.n) >= 0.0)
                continue;
            /* The optimum is on the disk boundary. Keep the tangent free. */
            radial[o] = 1;
            for (int j = 0; j < w.n; j++) {
                double dr = (h * jh[j] + k * jk[j]) / e_max;
                jk[j] = (h * jk[j] - k * jh[j]) / e_max;
                jh[j] = dr;
            }
        }
        for (int p = 0; p < count; p++) {
            const double *j = w.jacobian + (size_t)p * w.n;
            gradient[p] = ws_dot(j, w.residual, w.n);
            for (int q = 0; q <= p; q++)
                normal[p][q] = ws_dot(j, w.jacobian + (size_t)q * w.n, w.n);
            movable[p] = 1;
        }
        double max_gradient = 0.0;
        for (int o = 0; o < n_orbits; o++) {
            int p = 3 * o;
            if (lo[o] == hi[o] || (elements[p] <= lo[o] && gradient[p] > 0.0) ||
                (elements[p] >= hi[o] && gradient[p] < 0.0))
                movable[p] = 0;
            if (radial[o]) movable[p + 1] = 0;
            for (int j = 0; j < 3; j++)
                if (movable[p + j])
                    max_gradient = fmax(max_gradient, fabs(gradient[p + j]) /
                                        sqrt(fmax(normal[p+j][p+j], 1e-20)));
        }
        if (max_gradient <= 2e-6 * fmax(1.0, sqrt(loss))) {
            converged = 1;
            break;
        }
        int accepted = 0;
        for (int trial = 0; trial < 10 && *evaluations < max_evaluations; trial++) {
            double step[GM3_MAX_COORDS], candidate[GM3_MAX_COORDS];
            if (!gm3_lm_step(count, normal, gradient, movable, damping, step)) {
                damping *= 10.0;
                continue;
            }
            double scale = 1.0;
            for (int o = 0; o < n_orbits; o++) {
                int p = 3 * o;
                scale = fmin(scale, .3 / fmax(.3, fabs(step[p])));
                scale = fmin(scale, .2 / fmax(.2, hypot(step[p+1], step[p+2])));
            }
            for (int p = 0; p < count; p++) candidate[p] = elements[p] + scale * step[p];
            for (int o = 0; o < n_orbits; o++) {
                if (!radial[o]) continue;
                int p = 3 * o;
                double h = elements[p + 1], k = elements[p + 2];
                double angle = scale * step[p + 2] / e_max;
                candidate[p + 1] = h * cos(angle) - k * sin(angle);
                candidate[p + 2] = h * sin(angle) + k * cos(angle);
            }
            for (int o = 0; o < n_orbits; o++) gm3_clip(candidate + 3 * o, lo[o], hi[o], e_max);
            double next = gm3_evaluate(&w, candidate, 0, 0);
            (*evaluations)++;
            if (isfinite(next) && next < loss) {
                memcpy(elements, candidate, (size_t)count * sizeof(double));
                *chi2 = next;
                damping = fmax(damping / 3.0, 1e-12);
                accepted = 1;
                reuse = 1;
                break;
            }
            damping *= 4.0;
        }
        if (!accepted) break;
    }
    free(w.buffer);
    return converged;
}
