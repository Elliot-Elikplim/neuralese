/* Elementwise work on GPU tensors (docs/decisions/0017-gpu-elementwise.md).

   The compiler (compiler/fuse.nls) turns each expression of elementwise operations on f32, f64, i32 or i64 tensors into
   one kernel and, where the expression is evaluated, calls nls_fuse_wanted with its tensor operands. When one of them
   is on a GPU, it calls the expression's launch function, which calls nls_gpu_fuse here; otherwise the expression runs
   on the CPU as before, one operation at a time.

   nls_gpu_fuse checks what the CPU would check, with the CPU's messages and each operation's line: the tensors are on
   one device, the shapes broadcast, clamp's lo is not above hi, and for i32 tensors the numbers fit in an i32. The
   kernel checks integer overflow and division by zero itself (decision 0024). It makes the result, merges the axes as
   the CPU's iterator does (to at most four), works out how each operand is read and launches the kernel: 256 threads
   per block, four elements per thread when every operand is read in order.

   NLS_FUSE_CPU=1 sends CPU tensors through the same kernels, run on the CPU by nls_kcpu.h. That is how the tests
   check the kernels on machines without a GPU, and how anyone can compare them with the CPU's own code. */

#define NLS_FUSE_MAXNODES 64
#define NLS_FUSE_MAXX 16

static int nls_fuse_cpu_flag = -1;

/* Whether an expression with these tensor operands runs through its kernel. */
static bool nls_fuse_wanted(nls_tensor **x, int n) {
    for (int i = 0; i < n; i++) {
        if (x[i]->dev != NLS_DEV_CPU) return true;
    }
    if (nls_fuse_cpu_flag < 0) {
        const char *e = getenv("NLS_FUSE_CPU");
        nls_fuse_cpu_flag = e && strcmp(e, "1") == 0;
    }
    return nls_fuse_cpu_flag == 1;
}

/* A shape as text for a message (nls_tshp takes a tensor). */
static const char *nls_fuse_shp(int nd, const int64_t *shape) {
    nls_tensor t;
    memset(&t, 0, sizeof t);
    t.ndim = nd;
    for (int i = 0; i < nd; i++) t.shape[i] = shape[i];
    return nls_tshp(&t);
}

/* prog holds five numbers per node, children before parents (fuse.shape_program): kind, a, b, c, line.
   kind 0: tensor operand a; 1: number a; 2: the broadcast of nodes a and b, c saying what fails (add, subtract,
   multiply, divide, compare); 3: node a's shape; 5: clamp of node a with numbers b (lo) and c (hi). The numbers are
   s for f32 and f64 tensors and si for i32 and i64 ones.

   nls_fuse_prep finds the device of the expression's tensors (-1: the CPU) and the shape of every node, failing as
   the CPU would at the first operation that cannot broadcast. */
static int nls_fuse_prep(int dtype, const int64_t *prog, int nnodes, nls_tensor **x, int nx, const double *s,
                         const int64_t *si, int *nd, int64_t (*sh)[NLS_TMAX], long line) {
    bool ints = dtype == NLS_I32 || dtype == NLS_I64;
    static const char *const verbs[] = {"add", "subtract", "multiply", "divide", "compare"};
    int dev = -1;
    for (int i = 0; i < nx; i++) {
        if (x[i]->dev == NLS_DEV_CPU) continue;
        if (dev < 0) dev = x[i]->dev_index;
        else if (x[i]->dev_index != dev) {
            nls_tfail(line, "a tensor on cuda:%d and one on cuda:%d cannot be combined; move one with .to(\"cuda:%d\")",
                      dev, x[i]->dev_index, dev);
        }
    }
    if (dev >= 0) {
        for (int i = 0; i < nx; i++) {
            if (x[i]->dev == NLS_DEV_CPU) {
                nls_tfail(line, "a tensor on the CPU and one on cuda:%d cannot be combined; move it there with "
                          ".to(\"cuda:%d\"), or the other back with .to(\"cpu\")", dev, dev);
            }
        }
    }
    for (int i = 0; i < nx; i++) {
        if (x[i]->dtype != dtype) {
            nls_tfail(line, "tensor element types differ: %s and %s", nls_dtype_name[dtype], nls_dtype_name[x[i]->dtype]);
        }
    }
    /* the shape of every node, failing as the CPU would at the first operation that cannot broadcast */
    for (int i = 0; i < nnodes; i++) {
        const int64_t *p = prog + 5 * i;
        int kind = (int)p[0];
        long ln = (long)p[4];
        if (kind == 0) {
            nls_tensor *t = x[p[1]];
            nd[i] = t->ndim;
            for (int a = 0; a < t->ndim; a++) sh[i][a] = t->shape[a];
        } else if (kind == 1) {
            nd[i] = 0;
        } else if (kind == 2) {
            int A = (int)p[1], B = (int)p[2];
            for (int c = 1; dtype == NLS_I32 && c <= 2; c++) {   /* a number becomes an i32 tensor (nls_t_scalar_i) */
                const int64_t *q = prog + 5 * p[c];
                if (q[0] == 1 && si[q[1]] != (int32_t)si[q[1]]) nls_tfail(ln, "%lld does not fit in an i32", (long long)si[q[1]]);
            }
            int n = nd[A] > nd[B] ? nd[A] : nd[B];
            for (int a = 0; a < n; a++) {
                int ia = a - (n - nd[A]), ib = a - (n - nd[B]);
                int64_t u = ia >= 0 ? sh[A][ia] : 1, v = ib >= 0 ? sh[B][ib] : 1;
                if (u != v && u != 1 && v != 1) {
                    nls_tfail(ln, "cannot %s tensors of shapes %s and %s", verbs[p[3]], nls_fuse_shp(nd[A], sh[A]),
                              nls_fuse_shp(nd[B], sh[B]));
                }
                sh[i][a] = u == 1 ? v : u;
            }
            nd[i] = n;
        } else {
            int A = (int)p[1];
            nd[i] = nd[A];
            for (int a = 0; a < nd[A]; a++) sh[i][a] = sh[A][a];
            if (kind == 5 && (ints ? si[p[2]] > si[p[3]] : s[p[2]] > s[p[3]])) nls_tfail(ln, "clamp needs lo <= hi");
            if (kind == 5 && dtype == NLS_I32 && (si[p[2]] != (int32_t)si[p[2]] || si[p[3]] != (int32_t)si[p[3]]))
                nls_tfail(ln, "clamp bounds do not fit in an i32");
        }
    }
    return dev;
}

static nls_tensor *nls_gpu_fuse(int k, const char *kname, int dtype, const int64_t *prog, int nnodes, nls_tensor **x,
                                int nx, const double *s, const int64_t *si, int ns, nls_kfn cpu_fn, long line) {
    int nd[NLS_FUSE_MAXNODES];
    int64_t sh[NLS_FUSE_MAXNODES][NLS_TMAX];
    int dev = nls_fuse_prep(dtype, prog, nnodes, x, nx, s, si, nd, sh, line);
    int ro = nnodes - 1;
    nls_tensor *out = dev >= 0 ? nls_gpu_new(dtype, nd[ro], sh[ro], dev, line) : nls_t_new(dtype, nd[ro], sh[ro], 0, line);
    if (out->numel == 0) return out;
    if (dev >= 0) nls_gpu_capture_check(dev, "elementwise work", line);

    /* operands on the CPU may be views: the kernel reads contiguous tensors that start at their storage */
    nls_tensor *in[NLS_FUSE_MAXX];
    for (int i = 0; i < nx; i++) {
        in[i] = (nls_tcontig(x[i]) && x[i]->offset == 0) ? nls_t_retain(x[i]) : nls_t_clone(x[i], line);
    }
    /* strides of every operand on the result's axes (0 where broadcast), then axes merged as nls_titer_merge does */
    int n0 = out->ndim, m = 0;
    int64_t ms[NLS_TMAX], st[NLS_FUSE_MAXX + 1][NLS_TMAX], mst[NLS_FUSE_MAXX + 1][NLS_TMAX];
    for (int a = 0; a < n0; a++) st[0][a] = out->strides[a];
    for (int i = 0; i < nx; i++) {
        int lead = n0 - in[i]->ndim;
        for (int a = 0; a < n0; a++) {
            int j = a - lead;
            st[i + 1][a] = (j < 0 || in[i]->shape[j] == 1) ? 0 : in[i]->strides[j];
        }
    }
    for (int a = 0; a < n0; a++) {
        if (out->shape[a] == 1) continue;
        bool merge = m > 0;
        for (int i = 0; merge && i <= nx; i++) merge = mst[i][m - 1] == st[i][a] * out->shape[a];
        if (merge) {
            ms[m - 1] *= out->shape[a];
            for (int i = 0; i <= nx; i++) mst[i][m - 1] = st[i][a];
            continue;
        }
        if (m == 4) {
            nls_tfail(line, "elementwise work on the GPU takes at most 4 axes once broadcasting is taken into account; "
                      "this result has shape %s", nls_tshp(out));
        }
        ms[m] = out->shape[a];
        for (int i = 0; i <= nx; i++) mst[i][m] = st[i][a];
        m++;
    }
    int64_t d[4], as[NLS_FUSE_MAXX + 1][4];
    for (int a = 0; a < 4; a++) {   /* padded with axes of size 1 in front */
        int b = a - (4 - m);
        d[a] = b >= 0 ? ms[b] : 1;
        for (int i = 0; i <= nx; i++) as[i][a] = b >= 0 ? mst[i][b] : 0;
    }
    bool vec = true;
    int mode[NLS_FUSE_MAXX];
    for (int i = 0; i < nx; i++) {
        mode[i] = 0;
        for (int a = 0; a < 4; a++) {
            if (d[a] != 1 && as[i + 1][a] != as[0][a]) mode[i] = 1;
        }
        if (mode[i]) vec = false;
    }

    nls_klaunch L;
    nls_kstart(&L, k, -1, kname, line);
    int64_t n = out->numel, work = vec ? (n + 3) / 4 : n;
    if (dev >= 0) {
        int64_t blocks = (work + 255) / 256;
        L.block[0] = 256;
        L.grid[0] = (unsigned)(blocks < 65536 ? blocks : 65536);
    } else {
        L.block[0] = 32;    /* a few threads, so the loops over the elements are checked with more than one */
        L.grid[0] = 2;
    }
    L.block[1] = L.block[2] = L.grid[1] = L.grid[2] = 1;
    nls_karg_tensor(&L, out, "the result");
    for (int i = 0; i < nx; i++) nls_karg_tensor(&L, in[i], "an operand");
    for (int i = 0; i < ns; i++) {
        if (dtype == NLS_F32) nls_karg_f32(&L, s[i]);
        else if (dtype == NLS_F64) nls_karg_f64(&L, s[i]);
        else if (dtype == NLS_I32) nls_karg_i32(&L, si[i], "a number");   /* checked above to fit */
        else nls_karg_i64(&L, si[i]);
    }
    nls_karg_i64(&L, n);
    for (int a = 0; a < 4; a++) nls_karg_i64(&L, d[a]);
    for (int i = 0; i < nx; i++) {
        nls_karg_i64(&L, mode[i]);
        for (int a = 0; a < 4; a++) nls_karg_i64(&L, as[i + 1][a]);
    }
    nls_karg_i64(&L, vec ? 1 : 0);
    if (L.cpu) {
        static const int64_t none[] = {0};
        nls_kcpu_go(&L, cpu_fn, 0, 0, none);
    } else {
        nls_klaunch_go(&L);
    }
    for (int i = 0; i < nx; i++) nls_t_release(in[i]);
    return out;
}

/* -- reductions (decision 0028) -----------------------------------------------------------------------------------
   x.sum(), x.mean(), x.max() and x.min() of an elementwise expression x (or a plain tensor), over every element or
   along one axis, as one kernel (compiler/fuse.nls reduce_kernel). red: 0 sum, 1 mean, 2 max, 3 min. The checks and
   messages are the CPU's; the kernel's own checks (integer overflow, an i32 result that does not fit) stop the program
   at the reduction's line when the GPU is next waited for, or at once on the CPU. */

static const char *const nls_fred_names[] = {"sum", "mean", "max", "min"};

/* Merges axes ax[0..n) of shape sh (skipping size-1 ones) where every operand's strides allow, into at most three,
   padded in front with size 1 and stride 0. Returns false when more than three are left. */
static bool nls_fred_merge(const int *ax, int n, const int64_t *sh, int nx, int64_t (*st)[NLS_TMAX], int64_t *d,
                           int64_t (*ds)[3]) {
    int m = 0;
    int64_t ms[NLS_TMAX], mst[NLS_FUSE_MAXX][NLS_TMAX];
    for (int k = 0; k < n; k++) {
        int a = ax[k];
        if (sh[a] == 1) continue;
        bool merge = m > 0;
        for (int i = 0; merge && i < nx; i++) merge = mst[i][m - 1] == st[i][a] * sh[a];
        if (merge) {
            ms[m - 1] *= sh[a];
            for (int i = 0; i < nx; i++) mst[i][m - 1] = st[i][a];
            continue;
        }
        if (m == 3) return false;
        ms[m] = sh[a];
        for (int i = 0; i < nx; i++) mst[i][m] = st[i][a];
        m++;
    }
    for (int a = 0; a < 3; a++) {
        int b = a - (3 - m);
        d[a] = b >= 0 ? ms[b] : 1;
        for (int i = 0; i < nx; i++) ds[i][a] = b >= 0 ? mst[i][b] : 0;
    }
    return true;
}

/* t (contiguous, starting at its storage) copied to a contiguous tensor of the n0-axis shape sh it broadcasts to, for
   the reductions whose operands' strides leave too many axes to merge: the copies all merge into a few. On the GPU
   with std.gpu's expand kernels, which copy words of 4 or 8 bytes; 0 for other element sizes. */
static nls_tensor *nls_fred_expand(nls_tensor *t, int n0, const int64_t *sh, int dev, long line) {
    int esz = nls_dtype_size[t->dtype];
    if (dev >= 0 && esz != 4 && esz != 8) return 0;
    nls_tensor *o = dev >= 0 ? nls_gpu_new(t->dtype, n0, sh, dev, line) : nls_t_new(t->dtype, n0, sh, 0, line);
    int64_t d[NLS_TMAX], s[NLS_TMAX];
    int lead = n0 - t->ndim;
    for (int a = 0; a < NLS_TMAX; a++) {   /* padded in front to 8 axes */
        int b = a - (NLS_TMAX - n0), j = b - lead;
        d[a] = b >= 0 ? sh[b] : 1;
        s[a] = (b < 0 || j < 0 || t->shape[j] == 1) ? 0 : t->strides[j];
    }
    if (o->numel == 0) return o;
    if (dev < 0) {
        const char *src = nls_tdata(t);
        char *dst = nls_tdata(o);
        for (int64_t i = 0; i < o->numel; i++) {
            int64_t r = i, at = 0;
            for (int a = NLS_TMAX - 1; a >= 0; a--) {
                at += (r % d[a]) * s[a];
                r /= d[a];
            }
            memcpy(dst + i * esz, src + at * esz, (size_t)esz);
        }
        return o;
    }
    int k = nls_kfind(esz == 4 ? "nlsk_std_Dgpu_Dexpand__b32" : "nlsk_std_Dgpu_Dexpand__b64");
    if (k < 0) nls_tfail(line, "std.gpu's expand kernels are missing from this program");
    nls_klaunch L;
    nls_kstart(&L, k, dev, "gpu.expand", line);
    int64_t blocks = (o->numel + 255) / 256;
    L.block[0] = 256; L.block[1] = 1; L.block[2] = 1;
    L.grid[0] = (unsigned)(blocks < 65536 ? blocks : 65536); L.grid[1] = 1; L.grid[2] = 1;
    unsigned long long po = (unsigned long long)(uintptr_t)o->st->data, px = (unsigned long long)(uintptr_t)t->st->data;
    int64_t no = o->numel, nx = t->numel;
    nls_kput(&L, &po, 8);
    nls_kput(&L, &no, 8);
    nls_kput(&L, &px, 8);
    nls_kput(&L, &nx, 8);
    nls_karg_i64(&L, no);
    for (int a = 0; a < NLS_TMAX; a++) nls_karg_i64(&L, d[a]);
    for (int a = 0; a < NLS_TMAX; a++) nls_karg_i64(&L, s[a]);
    nls_klaunch_go(&L);
    return o;
}

/* The reduction's result: along axis (whole false) a tensor of x's element type, with a size-1 axis there when keep;
   over every element a 0-axis f64 or i64 tensor holding the combined value. *len is how many elements each output
   combines. */
static nls_tensor *nls_gpu_fred(int k, const char *kname, int dtype, const int64_t *prog, int nnodes, nls_tensor **x,
                                int nx, const double *s, const int64_t *si, int ns, nls_kfn cpu_fn, long line, int red,
                                bool whole, int64_t axis, bool keep, int64_t *len) {
    int nd[NLS_FUSE_MAXNODES];
    int64_t sh[NLS_FUSE_MAXNODES][NLS_TMAX];
    int dev = nls_fuse_prep(dtype, prog, nnodes, x, nx, s, si, nd, sh, line);
    int ro = nnodes - 1, n0 = nd[ro];
    const int64_t *shape = sh[ro];
    int adt = (dtype == NLS_I32 || dtype == NLS_I64) ? NLS_I64 : NLS_F64;
    int64_t numel = 1;
    for (int a = 0; a < n0; a++) numel *= shape[a];
    /* which axes are kept and which reduced, and the result's shape */
    int kept[NLS_TMAX], gone[NLS_TMAX], nk = 0, ng = 0, ond = 0;
    int64_t osh[NLS_TMAX];
    if (whole) {
        for (int a = 0; a < n0; a++) gone[ng++] = a;
        if (red >= 2 && numel == 0) nls_tfail(line, "%s of an empty tensor", nls_fred_names[red]);
    } else {
        nls_tensor v;
        memset(&v, 0, sizeof v);
        v.ndim = n0;
        int ra = nls_taxis(&v, axis, 0, line);
        if (red >= 2 && shape[ra] == 0) nls_tfail(line, "%s over an axis of size 0", nls_fred_names[red]);
        for (int a = 0; a < n0; a++) {
            if (a == ra) {
                gone[ng++] = a;
                if (keep) osh[ond++] = 1;
            } else {
                kept[nk++] = a;
                osh[ond++] = shape[a];
            }
        }
    }
    int odt = whole ? adt : dtype;
    nls_tensor *out = dev >= 0 ? nls_gpu_new(odt, ond, osh, dev, line) : nls_t_new(odt, ond, osh, 0, line);
    int64_t nout = out->numel, rlen = 1;
    for (int i = 0; i < ng; i++) rlen *= shape[gone[i]];
    *len = rlen;
    if (nout == 0) return out;
    if (dev >= 0) nls_gpu_capture_check(dev, whole ? "a reduction to a number" : "a reduction", line);

    /* operands on the CPU may be views: the kernel reads contiguous tensors that start at their storage */
    nls_tensor *in[NLS_FUSE_MAXX];
    for (int i = 0; i < nx; i++) {
        in[i] = (nls_tcontig(x[i]) && x[i]->offset == 0) ? nls_t_retain(x[i]) : nls_t_clone(x[i], line);
    }
    int64_t st[NLS_FUSE_MAXX][NLS_TMAX];
    for (int i = 0; i < nx; i++) {
        int lead = n0 - in[i]->ndim;
        for (int a = 0; a < n0; a++) {
            int j = a - lead;
            st[i][a] = (j < 0 || in[i]->shape[j] == 1) ? 0 : in[i]->strides[j];
        }
    }
    int64_t od[3], os[NLS_FUSE_MAXX][3], ed[3], es[NLS_FUSE_MAXX][3];
    bool merged = nls_fred_merge(kept, nk, shape, nx, st, od, os) && nls_fred_merge(gone, ng, shape, nx, st, ed, es);
    if (!merged) {   /* broadcasting split the axes: read the broadcast operands from full-shape copies instead */
        merged = true;
        for (int i = 0; merged && i < nx; i++) {
            bool full = in[i]->ndim == n0;
            for (int a = 0; full && a < n0; a++) full = in[i]->shape[a] == shape[a];
            if (full) continue;
            nls_tensor *e = nls_fred_expand(in[i], n0, shape, dev, line);
            if (!e) {
                merged = false;
                break;
            }
            nls_t_release(in[i]);
            in[i] = e;
            for (int a = 0; a < n0; a++) st[i][a] = shape[a] == 1 ? 0 : e->strides[a];
        }
        merged = merged && nls_fred_merge(kept, nk, shape, nx, st, od, os) &&
                 nls_fred_merge(gone, ng, shape, nx, st, ed, es);
    }
    if (!merged) {
        nls_tensor v;
        memset(&v, 0, sizeof v);
        v.ndim = n0;
        for (int a = 0; a < n0; a++) v.shape[a] = shape[a];
        nls_tfail(line, "a reduction on the GPU takes at most 3 kept and 3 reduced axes once broadcasting is taken "
                  "into account; this one is of shape %s", nls_tshp(&v));
    }

    /* a block per output when every operand reads the reduced run in order and the runs are long enough to share
       among a block's threads; else a thread per output. Few outputs with long runs are split into parts. */
    bool cpu = dev < 0, inorder = true;
    for (int i = 0; i < nx; i++) inorder = inorder && (es[i][2] == 1 || es[i][2] == 0);
    bool rows = inorder && (rlen >= (cpu ? 8 : 64) || nout == 1);
    int64_t np = 1;
    if (rows) {
        int64_t want = cpu ? 4 : 512, piece = cpu ? 16 : 4096;
        if (nout < want && rlen > 2 * piece) {
            np = (rlen + piece - 1) / piece;
            if (np > (want + nout - 1) / nout) np = (want + nout - 1) / nout;
        }
    } else {
        int64_t want = cpu ? 8 : 65536, piece = cpu ? 8 : 256;
        if (nout < want && rlen > 2 * piece) {
            np = (rlen + piece - 1) / piece;
            if (np > (want + nout - 1) / nout) np = (want + nout - 1) / nout;
        }
    }
    if (np < 1) np = 1;
    int64_t chunk = (rlen + np - 1) / np;
    if (chunk < 1) chunk = 1;
    np = (rlen + chunk - 1) / chunk;
    if (np < 1) np = 1;
    int64_t pshape[1] = {np > 1 ? nout * np : 0};
    nls_tensor *part = dev >= 0 ? nls_gpu_new(adt, 1, pshape, dev, line) : nls_t_new(adt, 1, pshape, 0, line);

    static const int64_t shared[] = {256 * 8};
    for (int phase = 1; phase <= (np > 1 ? 2 : 1); phase++) {
        bool r2 = phase == 2 || rows;
        int64_t items = phase == 2 ? nout : nout * np;
        nls_klaunch L;
        nls_kstart(&L, k, -1, kname, line);
        int64_t threads = cpu ? 32 : 256, blocks = r2 ? items : (items + threads - 1) / threads;
        L.block[0] = (unsigned)threads;
        L.grid[0] = (unsigned)(cpu ? 2 : blocks < 65536 ? blocks : 65536);
        L.block[1] = L.block[2] = L.grid[1] = L.grid[2] = 1;
        nls_karg_tensor(&L, out, "the result");
        nls_karg_tensor(&L, part, "the parts");
        for (int i = 0; i < nx; i++) nls_karg_tensor(&L, in[i], "an operand");
        for (int i = 0; i < ns; i++) {
            if (dtype == NLS_F32) nls_karg_f32(&L, s[i]);
            else if (dtype == NLS_F64) nls_karg_f64(&L, s[i]);
            else if (dtype == NLS_I32) nls_karg_i32(&L, si[i], "a number");   /* checked to fit by nls_fuse_prep */
            else nls_karg_i64(&L, si[i]);
        }
        int64_t head[] = {nout, phase == 2 ? np : rlen, rlen, phase == 2 ? 1 : np, phase == 2 ? np : chunk, phase,
                          r2 ? 1 : 0, od[0], od[1], od[2], ed[0], ed[1], ed[2]};
        for (int i = 0; i < 13; i++) nls_karg_i64(&L, head[i]);
        for (int i = 0; i < nx; i++) {
            for (int a = 0; a < 3; a++) nls_karg_i64(&L, os[i][a]);
            for (int a = 0; a < 3; a++) nls_karg_i64(&L, es[i][a]);
        }
        if (L.cpu) nls_kcpu_go(&L, cpu_fn, 1, 1, shared);
        else nls_klaunch_go(&L);
    }
    nls_t_release(part);
    for (int i = 0; i < nx; i++) nls_t_release(in[i]);
    return out;
}

/* A whole reduction's value, read back from the GPU (which waits for it, so a failed check stops the program here).
   mean divides by the element count; the mean of no elements is NaN, as on the CPU. */
static void nls_fred_read(nls_tensor *r, void *v, long line) {
    if (r->dev == NLS_DEV_CPU) {
        memcpy(v, nls_tdata(r), 8);
    } else {
        nls_gpu_wait(r->dev_index, line);
        nls_gpu_ok(nls_cu.MemcpyDtoH(v, (nls_cuptr)(uintptr_t)r->st->data, 8), "reading a reduction's result", line);
    }
    nls_t_release(r);
}
static double nls_fred_f(nls_tensor *r, int red, int64_t len, long line) {
    double v;
    nls_fred_read(r, &v, line);
    if (red == 1) return len ? v / (double)len : NAN;
    return v;
}
static int64_t nls_fred_i(nls_tensor *r, long line) {
    int64_t v;
    nls_fred_read(r, &v, line);
    return v;
}

/* -- conversions (decision 0041) -----------------------------------------------------------------------------------
   x.f32(), x.bf16() and the others between f32, f64, i32, i64, f16, bf16, f8e4m3 and f8e5m2 on a GPU tensor, as one
   kernel (compiler/fuse.nls cast_kernel) into a new tensor of x's shape on x's GPU. The kernel's check (a value that
   does not fit an integer type) stops the program at the conversion's line when the GPU is next waited for, or at once
   on the CPU. */
static nls_tensor *nls_gpu_cast(int k, int dtype, nls_tensor *x, nls_kfn cpu_fn, long line) {
    int dev = x->dev == NLS_DEV_CUDA ? x->dev_index : -1;
    nls_tensor *out = dev >= 0 ? nls_gpu_new(dtype, x->ndim, x->shape, dev, line) : nls_t_new(dtype, x->ndim, x->shape, 0, line);
    if (out->numel == 0) return out;
    if (dev >= 0) nls_gpu_capture_check(dev, "a conversion", line);
    nls_tensor *in = (nls_tcontig(x) && x->offset == 0) ? nls_t_retain(x) : nls_t_clone(x, line);
    nls_klaunch L;
    L.k = k; L.dev = -1; L.cpu = 0; L.kname = "conversion"; L.line = line; L.n = 0; L.nst = 0;
    int64_t n = out->numel;
    if (dev >= 0) {
        int64_t blocks = (n + 255) / 256;
        L.block[0] = 256;
        L.grid[0] = (unsigned)(blocks < 65536 ? blocks : 65536);
    } else {
        L.block[0] = 32;
        L.grid[0] = 2;
    }
    L.block[1] = L.block[2] = L.grid[1] = L.grid[2] = 1;
    nls_karg_tensor(&L, out, "the result");
    nls_karg_tensor(&L, in, "the tensor");
    nls_karg_i64(&L, n);
    if (L.cpu) {
        static const int64_t none[] = {0};
        nls_kcpu_go(&L, cpu_fn, 0, 0, none);
    } else {
        nls_klaunch_go(&L);
    }
    nls_t_release(in);
    return out;
}
