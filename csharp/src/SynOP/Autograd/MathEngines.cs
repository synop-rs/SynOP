using System;
using System.Runtime.InteropServices;
using SynOP.Native;

namespace SynOP.Autograd
{
    /// <summary>
    /// Managed .NET / Unity IL2CPP bindings for Layer 1 Algebra (PrimeField, SO3, SE3),
    /// Layer 2 Geometry (MetricTensor, Wedge), and Layer 3 Analysis (Manifold, Norm, Quadrature).
    /// </summary>
    public static class MathEngines
    {
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern uint synop_algebra_prime_field_mul(ulong p, ulong a, ulong b, out ulong result);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern uint synop_algebra_prime_field_inv(ulong p, ulong a, out ulong result);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern uint synop_algebra_so3_exp_map(double[] omega3, double[] outR9);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern uint synop_algebra_so3_log_map(double[] r9, double[] outOmega3);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern uint synop_geometry_metric_raise_index(UIntPtr dim, double[] g, double[] vCov, double[] outContra);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern uint synop_geometry_wedge_product(UIntPtr dim, double[] u, double[] v, double[] outMat);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern uint synop_analysis_simplex_project(UIntPtr dim, double[] x, double[] outProj);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern uint synop_analysis_birkhoff_riemannian_step(
            UIntPtr n, UIntPtr sinkhornIters, double[] x, double[] grad, double lr, double[] outNext);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern uint synop_analysis_vector_norm(UIntPtr dim, double[] x, uint normKind, out double outNorm);

        public static double[] So3ExpMap(double[] omega3)
        {
            if (omega3 == null || omega3.Length != 3) throw new ArgumentException("Expected 3-element omega.");
            var r = new double[9];
            uint st = synop_algebra_so3_exp_map(omega3, r);
            if (st != 0) throw new InvalidOperationException($"synop_algebra_so3_exp_map failed with status {st}");
            return r;
        }

        public static double[] BirkhoffRiemannianStep(int n, int sinkhornIters, double[] x, double[] grad, double lr)
        {
            var next = new double[n * n];
            uint st = synop_analysis_birkhoff_riemannian_step((UIntPtr)n, (UIntPtr)sinkhornIters, x, grad, lr, next);
            if (st != 0) throw new InvalidOperationException($"synop_analysis_birkhoff_riemannian_step failed with status {st}");
            return next;
        }
    }
}
