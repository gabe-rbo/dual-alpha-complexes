# Driver for the ORIGINAL (unmodified) Carlsson & Carlsson Maple code.
# Parameters come from environment variables (set by benchmark/run.py):
#   DA_DIR  the authors' main directory (their worksheets are meant to run from there)
#   DA_IN   whitespace-separated text file, one point per row (N rows, M columns)
#   DA_OUT  output file
#   DA_N, DA_M, DA_R, DA_DIM   points, ambient dimension, radius r (ball radius), max simplex dimension
# Library load follows their worksheets: read("include") from the main directory.
# Timed: ONLY the call getalpha(A, r, dim) (their own entry point: builds the power diagram / Cech graph and
# decides every candidate simplex up to dimension DA_DIM). Library load, Compiler:-Compile, I/O are outside.
dir0 := getenv("DA_DIR"):
fin := getenv("DA_IN"): fout := getenv("DA_OUT"):
N := parse(getenv("DA_N")): M := parse(getenv("DA_M")):
r := parse(getenv("DA_R")): dim := parse(getenv("DA_DIM")):
currentdir(dir0):
read("include"):
raw := readdata(fin, float, M):
A := Matrix(raw, datatype=float[8]):
r := evalf(r):
# warm-up on a tiny cloud of the same ambient dimension (untimed), then DA_REPS timed repetitions (best kept)
Aw := Matrix(readdata(fin, float, M)[1..min(N,25)], datatype=float[8]):
Yw, Ww := getalpha(Aw, r, min(dim,1)):
reps := parse(getenv("DA_REPS")):
t1 := infinity: tot := 0:
for rep from 1 to reps do
    t0 := time[real]():
    Y, W := getalpha(A, r, dim):
    dt := time[real]() - t0:
    t1 := min(t1, dt): tot := tot + dt:
    if tot > 60 then break fi:   # time budget: no more repetitions once 60 s were spent
od:
sizes := [seq(Y:-numsimps(k), k=0..dim)]:
fd := fopen(fout, WRITE, TEXT):
fprintf(fd, "TIME %.6f\n", t1):
fprintf(fd, "SIZES %a\n", sizes):
for k from 0 to dim do
    S := Y:-getmat(k):
    n, l := Dimension(S):
    fprintf(fd, "DIM %d %d\n", k, n):
    for i from 1 to n do
        for j from 1 to l do fprintf(fd, "%d ", S[i,j]): od:
        fprintf(fd, "\n"):
    od:
od:
fclose(fd):
quit:
