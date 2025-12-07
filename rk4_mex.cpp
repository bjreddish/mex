#include "mex.h"
#include <vector>

mxArray* callFunctionHandle(const mxArray* f, double t, const mxArray* x)
{
    mxArray* lhs[1];
    mxArray* rhs[3];

    rhs[0] = const_cast<mxArray*>(f);
    rhs[1] = mxCreateDoubleScalar(t);
    rhs[2] = const_cast<mxArray*>(x);

    // dx = f(t, x)
    if (mexCallMATLAB(1, lhs, 3, rhs, "feval"))
        mexErrMsgTxt("Error calling function handle.");

    mxDestroyArray(rhs[1]);
    return lhs[0];   // return dx
}

void mexFunction(int nlhs, mxArray* plhs[],
                 int nrhs, const mxArray* prhs[])
{
    // --------------------------
    // Check inputs
    // --------------------------
    if (nrhs != 5)
        mexErrMsgTxt("Usage: [t, X] = rk4_mex(f, x0, t0, tf, dt)");

    const mxArray* f = prhs[0];        // function handle
    const mxArray* x0_arr = prhs[1];   // initial state
    double t0 = mxGetScalar(prhs[2]);
    double tf = mxGetScalar(prhs[3]);
    double dt = mxGetScalar(prhs[4]);

    mwSize n = mxGetNumberOfElements(x0_arr);

    // Copy x0 into a vector
    std::vector<double> x(n);
    double* x0_ptr = mxGetPr(x0_arr);
    for (mwSize i = 0; i < n; i++)
        x[i] = x0_ptr[i];

    // --------------------------
    // Time vector length
    // --------------------------
    mwSize steps = static_cast<mwSize>((tf - t0) / dt) + 1;

    // Allocate outputs:
    // t: steps x 1
    plhs[0] = mxCreateDoubleMatrix(steps, 1, mxREAL);
    double* t_out = mxGetPr(plhs[0]);

    // X: steps x n
    plhs[1] = mxCreateDoubleMatrix(steps, n, mxREAL);
    double* X_out = mxGetPr(plhs[1]);

    // --------------------------
    // Integration loop
    // --------------------------
    double t = t0;

    for (mwSize k = 0; k < steps; k++)
    {
        // Store t and x
        t_out[k] = t;
        for (mwSize i = 0; i < n; i++)
            X_out[k + i * steps] = x[i];   // MATLAB uses column-major

        // Skip final iteration
        if (k == steps - 1)
            break;

        // Convert x to mxArray for function call
        mxArray* x_arr = mxCreateDoubleMatrix(n, 1, mxREAL);
        double* xp = mxGetPr(x_arr);
        for (mwSize i = 0; i < n; i++)
            xp[i] = x[i];

        // Run RK4 stages
        mxArray *k1_arr = callFunctionHandle(f, t, x_arr);
        mxArray *k2_arr, *k3_arr, *k4_arr;
        double* k1 = mxGetPr(k1_arr);

        // x + dt/2*k1
        for (mwSize i = 0; i < n; i++)
            xp[i] = x[i] + 0.5 * dt * k1[i];
        k2_arr = callFunctionHandle(f, t + dt/2, x_arr);
        double* k2 = mxGetPr(k2_arr);

        // x + dt/2*k2
        for (mwSize i = 0; i < n; i++)
            xp[i] = x[i] + 0.5 * dt * k2[i];
        k3_arr = callFunctionHandle(f, t + dt/2, x_arr);
        double* k3 = mxGetPr(k3_arr);

        // x + dt*k3
        for (mwSize i = 0; i < n; i++)
            xp[i] = x[i] + dt * k3[i];
        k4_arr = callFunctionHandle(f, t + dt, x_arr);
        double* k4 = mxGetPr(k4_arr);

        // Update x
        for (mwSize i = 0; i < n; i++)
            x[i] = x[i] + (dt/6.0) * (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]);

        t += dt;

        // Clean up
        mxDestroyArray(x_arr);
        mxDestroyArray(k1_arr);
        mxDestroyArray(k2_arr);
        mxDestroyArray(k3_arr);
        mxDestroyArray(k4_arr);
    }
}