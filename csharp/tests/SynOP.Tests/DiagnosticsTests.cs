using System;
using System.Runtime.CompilerServices;
using System.Text.Json;
using SynOP.Inspect;
using SynOP.Native;
using SynOP.Safety;
using Xunit;

namespace SynOP.Tests
{
    public sealed class DiagnosticsTests
    {
        [Fact]
        public void All5DiagnosticsPodSizesMatchC99StaticAsserts()
        {
            Assert.Equal(80, Unsafe.SizeOf<SynopJacobianSpectrumInfoNative>());
            Assert.Equal(56, Unsafe.SizeOf<SynopGradCheckInfoNative>());
            Assert.Equal(48, Unsafe.SizeOf<SynopAdjointCheckInfoNative>());
            Assert.Equal(112, Unsafe.SizeOf<SynopTensorNormInfoNative>());
            Assert.Equal(64, Unsafe.SizeOf<SynopLayerHealthInfoNative>());
            Assert.Equal(120, Unsafe.SizeOf<SynopLogitEntropyForensicsInfoNative>());
        }

        [Fact]
        public void LogitEntropyAndWarningFormattingWorkEndToEnd()
        {
            using var logits = SynOP.Core.Tensor.FromF32(new float[] { 100f, 0f, 0f, 0f }, new long[] { 1, 4 }).Unwrap();
            LogitEntropyForensicsInfo info = InspectOps.AnalyzeLogitEntropy(logits).Unwrap();
            Assert.Equal(1UL, info.OverflowRiskPositions);
            Assert.Equal(1UL, info.LowEntropyPositions);
            Assert.Equal(0UL, info.NonFiniteCount);
            Assert.Equal(100.0, info.MeanTop1Top2Margin, 5);
            Assert.True(info.HasAlerts);

            using var rep = InspectReport.Create(17UL).Unwrap();
            rep.PushFinding(InspectSeverity.Critical, 3u, "NaN alert C#").Unwrap();
            string warnings = rep.FormatWarnings(InspectSeverity.Warn).Unwrap();
            Assert.Contains("[SYNOP CRITICAL] step=17", warnings);
            Assert.Contains("NaN alert C#", warnings);
        }

        [Fact]
        public void JacobianLensExactMatrixFreeAndSensitivityWorkEndToEnd()
        {
            // 2x3 row-major matrix J = [[3, 0, 0], [0, 4, 0]] -> singular values [4, 3]
            double[] jacDiag =
            {
                3.0, 0.0, 0.0,
                0.0, 4.0, 0.0,
            };

            JacobianSpectrumResult exact = JacobianLens.AnalyzeExactMatrix(jacDiag, 2, 3).Unwrap();
            Assert.Equal(3UL, exact.Info.InDim);
            Assert.Equal(2UL, exact.Info.OutDim);
            Assert.Equal(4.0, exact.Info.SigmaMax, 6);
            Assert.Equal(3.0, exact.Info.SigmaMin, 6);
            Assert.Equal(4.0 / 3.0, exact.Info.ConditionNumber, 6);
            Assert.Equal(25.0, exact.Info.FrobeniusNormSq, 6);
            Assert.Equal(5.0, exact.Info.FrobeniusNorm, 6);
            Assert.Equal(25.0 / 16.0, exact.Info.StableRank, 6);
            Assert.True(exact.Info.EffectiveRank > 1.0 && exact.Info.EffectiveRank <= 2.0);
            Assert.Equal(2, exact.SingularValues.Length);
            Assert.Equal(4.0, exact.SingularValues[0], 6);
            Assert.Equal(3.0, exact.SingularValues[1], 6);

            // Matrix-free JVP / VJP for a 3x3 matrix with known singular values [5.0, 2.0, 0.5]
            double[] mat =
            {
                5.0, 0.0, 0.0,
                0.0, 2.0, 0.0,
                0.0, 0.0, 0.5,
            };
            JacobianSpectrumResult mf = JacobianLens.AnalyzeMatrixFree(
                inDim: 3,
                outDim: 3,
                jvp: (ReadOnlySpan<double> v, Span<double> y) =>
                {
                    for (int r = 0; r < 3; r++)
                    {
                        double acc = 0.0;
                        for (int c = 0; c < 3; c++)
                        {
                            acc += mat[r * 3 + c] * v[c];
                        }
                        y[r] = acc;
                    }
                    return SynopStatus.Ok;
                },
                vjp: (ReadOnlySpan<double> u, Span<double> x) =>
                {
                    for (int c = 0; c < 3; c++)
                    {
                        double acc = 0.0;
                        for (int r = 0; r < 3; r++)
                        {
                            acc += mat[r * 3 + c] * u[r];
                        }
                        x[c] = acc;
                    }
                    return SynopStatus.Ok;
                },
                powerIters: 24,
                topK: 3,
                hutchinsonProbes: 64,
                seed: 1234UL
            ).Unwrap();

            Assert.Equal(3UL, mf.Info.InDim);
            Assert.Equal(3UL, mf.Info.OutDim);
            Assert.InRange(mf.Info.SigmaMax, 4.95, 5.05);
            Assert.True(mf.SingularValues.Length >= 1);
            Assert.InRange(mf.SingularValues[0], 4.95, 5.05);

            // Sensitivity map on J = [[3, 4, 0], [0, 0, 5]]:
            // column L2s = [3, 4, 5], row L2s = [5, 5]
            double[] jacSens =
            {
                3.0, 4.0, 0.0,
                0.0, 0.0, 5.0,
            };
            JacobianSensitivityResult sens = JacobianLens.Sensitivity(jacSens, 2, 3).Unwrap();
            Assert.Equal(3, sens.InputSensitivities.Length);
            Assert.Equal(2, sens.OutputSensitivities.Length);
            Assert.Equal(3.0, sens.InputSensitivities[0], 6);
            Assert.Equal(4.0, sens.InputSensitivities[1], 6);
            Assert.Equal(5.0, sens.InputSensitivities[2], 6);
            Assert.Equal(5.0, sens.OutputSensitivities[0], 6);
            Assert.Equal(5.0, sens.OutputSensitivities[1], 6);
        }

        [Fact]
        public void GradientCheckerRichardson4thBeatsCentral2ndAndCatchesAdjointAndHessianBugs()
        {
            // f(x) = sum_i (sin(x_i) + exp(0.5 * x_i)), grad_i = cos(x_i) + 0.5 * exp(0.5 * x_i)
            double[] x = { 0.7, -0.4, 1.1, 0.25 };
            double[] analyticGrad = new double[x.Length];
            for (int i = 0; i < x.Length; i++)
            {
                analyticGrad[i] = Math.Cos(x[i]) + 0.5 * Math.Exp(0.5 * x[i]);
            }

            static SynopStatus EvalObjective(ReadOnlySpan<double> pt, out double val)
            {
                double sum = 0.0;
                for (int i = 0; i < pt.Length; i++)
                {
                    sum += Math.Sin(pt[i]) + Math.Exp(0.5 * pt[i]);
                }
                val = sum;
                return SynopStatus.Ok;
            }

            // Use eps = 1e-2 so O(h), O(h^2), and O(h^4) truncation orders are starkly separated.
            GradCheckResult fwd = GradientChecker.CheckScalarGrad(
                x, analyticGrad, EvalObjective,
                method: FiniteDiffMethod.Forward1st, eps: 1e-2, rtol: 1e-1, atol: 1e-1).Unwrap();
            GradCheckResult cen = GradientChecker.CheckScalarGrad(
                x, analyticGrad, EvalObjective,
                method: FiniteDiffMethod.Central2nd, eps: 1e-2, rtol: 1e-3, atol: 1e-3).Unwrap();
            GradCheckResult rich = GradientChecker.CheckScalarGrad(
                x, analyticGrad, EvalObjective,
                method: FiniteDiffMethod.Richardson4th, eps: 1e-2, rtol: 1e-6, atol: 1e-7).Unwrap();

            Assert.Equal(FiniteDiffMethod.Forward1st, fwd.Info.Method);
            Assert.Equal(FiniteDiffMethod.Central2nd, cen.Info.Method);
            Assert.Equal(FiniteDiffMethod.Richardson4th, rich.Info.Method);
            Assert.True(cen.Info.Passed);
            Assert.True(rich.Info.Passed);
            Assert.Equal(x.Length, rich.NumericGrad.Length);
            Assert.True(rich.Info.MaxAbsErr < cen.Info.MaxAbsErr * 1e-3,
                $"Expected Richardson 4th ({rich.Info.MaxAbsErr:E3}) << Central 2nd ({cen.Info.MaxAbsErr:E3})");
            Assert.True(cen.Info.MaxAbsErr < fwd.Info.MaxAbsErr,
                $"Expected Central 2nd ({cen.Info.MaxAbsErr:E3}) < Forward 1st ({fwd.Info.MaxAbsErr:E3})");

            // Adjoint VJP/JVP check on non-square 2x3 matrix A
            double[] a =
            {
                1.5, -2.0, 0.75,
                -0.5, 3.0, 1.25,
            };

            SynopStatus JvpA(ReadOnlySpan<double> v, Span<double> y)
            {
                for (int r = 0; r < 2; r++)
                {
                    double acc = 0.0;
                    for (int c = 0; c < 3; c++)
                    {
                        acc += a[r * 3 + c] * v[c];
                    }
                    y[r] = acc;
                }
                return SynopStatus.Ok;
            }

            SynopStatus VjpAGood(ReadOnlySpan<double> u, Span<double> g)
            {
                for (int c = 0; c < 3; c++)
                {
                    double acc = 0.0;
                    for (int r = 0; r < 2; r++)
                    {
                        acc += a[r * 3 + c] * u[r];
                    }
                    g[c] = acc;
                }
                return SynopStatus.Ok;
            }

            SynopStatus VjpASignFlipBug(ReadOnlySpan<double> u, Span<double> g)
            {
                VjpAGood(u, g);
                g[1] = -g[1]; // Deliberate sign-flip bug in VJP
                return SynopStatus.Ok;
            }

            AdjointCheckInfo adjGood = GradientChecker.CheckAdjoint(
                inDim: 3, outDim: 2, jvp: JvpA, vjp: VjpAGood, numProbes: 12, seed: 77UL).Unwrap();
            Assert.True(adjGood.Passed);
            Assert.Equal(12UL, adjGood.NumProbes);
            Assert.Equal(0UL, adjGood.NonFiniteCount);
            Assert.True(adjGood.MaxAbsErr < 1e-10);

            AdjointCheckInfo adjBug = GradientChecker.CheckAdjoint(
                inDim: 3, outDim: 2, jvp: JvpA, vjp: VjpASignFlipBug, numProbes: 12, seed: 77UL).Unwrap();
            Assert.False(adjBug.Passed);
            Assert.True(adjBug.MaxAbsErr > 1e-2);

            // Hessian symmetry check: symmetric vs asymmetric 3x3 operator
            double[] symH =
            {
                2.0, 0.5, -1.0,
                0.5, 3.0,  0.25,
                -1.0, 0.25, 4.0,
            };
            double[] asymH =
            {
                2.0,  1.5, -1.0,
                -0.5, 3.0,  0.25,
                -1.0, 0.25, 4.0,
            };

            SynopStatus Mul3x3(double[] m, ReadOnlySpan<double> v, Span<double> y)
            {
                for (int r = 0; r < 3; r++)
                {
                    y[r] = m[r * 3] * v[0] + m[r * 3 + 1] * v[1] + m[r * 3 + 2] * v[2];
                }
                return SynopStatus.Ok;
            }

            AdjointCheckInfo hessSym = GradientChecker.CheckHessianSymmetry(
                dim: 3, hvp: (v, y) => Mul3x3(symH, v, y), numProbes: 10, seed: 99UL).Unwrap();
            Assert.True(hessSym.Passed);
            Assert.True(hessSym.MaxAbsErr < 1e-10);

            AdjointCheckInfo hessAsym = GradientChecker.CheckHessianSymmetry(
                dim: 3, hvp: (v, y) => Mul3x3(asymH, v, y), numProbes: 10, seed: 99UL).Unwrap();
            Assert.False(hessAsym.Passed);
            Assert.True(hessAsym.MaxAbsErr > 1e-2);
        }

        [Fact]
        public void NormCheckerComputes1DAnd2DTensorNorms()
        {
            float[] vec = { 3.0f, -4.0f, 0.0f, 0.0f };
            TensorNormInfo info1d = NormChecker.ComputeTensorNorms(vec).Unwrap();
            Assert.Equal(4UL, info1d.Numel);
            Assert.Equal(0UL, info1d.NanCount);
            Assert.Equal(7.0, info1d.L1Norm, 5);
            Assert.Equal(5.0, info1d.L2Norm, 5);
            Assert.Equal(4.0, info1d.LinfNorm, 5);
            Assert.Equal(0.5, info1d.ZeroFraction, 5);
            Assert.False(info1d.HasSpectralNorm);
            Assert.Equal(-1.0, info1d.SpectralNorm);
            Assert.True(double.IsFinite(info1d.Fp8E4m3HeadroomDb));

            // 2x2 diagonal matrix [[3, 0], [0, 1]]: spectral_norm = 3, frob^2 = 10, stable_rank = 10/9
            float[] mat2d = { 3.0f, 0.0f, 0.0f, 1.0f };
            TensorNormInfo info2d = NormChecker.ComputeTensorNorms(mat2d, rows: 2, cols: 2, powerIters: 32).Unwrap();
            Assert.Equal(4UL, info2d.Numel);
            Assert.True(info2d.HasSpectralNorm);
            Assert.True(info2d.HasStableRank);
            Assert.InRange(info2d.SpectralNorm, 2.99, 3.01);
            Assert.InRange(info2d.StableRank, (10.0 / 9.0) - 0.02, (10.0 / 9.0) + 0.02);
        }

        [Fact]
        public void DiagnosticsSuiteObservesRecordsExportsJsonMarkdownHtmlAndDetectsCritical()
        {
            using DiagnosticsSuite suite = DiagnosticsSuite.Create("synop-csharp-diag-model").Unwrap();
            Assert.True(suite.IsValid);
            Assert.False(suite.HasCritical().Unwrap());

            float[] weights = { 1.0f, 0.5f, -0.5f, 1.0f };
            float[] grads = { 0.05f, -0.02f, 0.03f, 0.01f };
            float[] updates = { 0.001f, -0.0005f, 0.0008f, 0.0002f };

            LayerHealthInfo h1 = suite.ObserveLayer(
                step: 10UL,
                pathId: 101u,
                layerName: "encoder.block0.proj",
                weights: weights,
                rows: 2,
                cols: 2,
                grads: grads,
                updates: updates,
                clipThreshold: 1.0).Unwrap();

            Assert.Equal(101u, h1.PathId);
            Assert.True(h1.WeightL2 > 0.0);
            Assert.True(h1.GradL2 > 0.0);
            Assert.True(h1.UpdateL2 > 0.0);
            Assert.False(h1.ClipSaturated);
            Assert.False(h1.HasCritical);

            double[] jac = { 1.2, 0.0, 0.0, 0.9 };
            JacobianSpectrumResult jacSpec = JacobianLens.AnalyzeExactMatrix(jac, 2, 2).Unwrap();
            suite.RecordJacobian(101u, "encoder.block0.proj", jacSpec.Info).Unwrap();

            // Record a passing scalar grad check -> still no critical findings
            double[] x = { 0.5, -0.25 };
            double[] g = { 0.5, -0.25 };
            GradCheckResult passGc = GradientChecker.CheckScalarGrad(
                x,
                g,
                (ReadOnlySpan<double> p, out double v) =>
                {
                    v = 0.5 * (p[0] * p[0] + p[1] * p[1]);
                    return SynopStatus.Ok;
                },
                method: FiniteDiffMethod.Central2nd,
                eps: 1e-5).Unwrap();
            Assert.True(passGc.Info.Passed);
            suite.RecordGradCheck(101u, "quadratic_loss", passGc.Info).Unwrap();
            Assert.False(suite.HasCritical().Unwrap());

            // Export RFC 8259 JSON, Markdown, and self-contained SVG HTML
            string json = suite.ExportJson().Unwrap();
            Assert.False(string.IsNullOrWhiteSpace(json));
            using (JsonDocument doc = JsonDocument.Parse(json))
            {
                Assert.Equal(JsonValueKind.Object, doc.RootElement.ValueKind);
            }
            Assert.Contains("synop-csharp-diag-model", json);
            Assert.Contains("encoder.block0.proj", json);

            string markdown = suite.ExportMarkdown().Unwrap();
            Assert.False(string.IsNullOrWhiteSpace(markdown));
            Assert.Contains("synop-csharp-diag-model", markdown);
            Assert.Contains("encoder.block0.proj", markdown);

            string html = suite.ExportHtml().Unwrap();
            Assert.False(string.IsNullOrWhiteSpace(html));
            Assert.Contains("<svg", html, StringComparison.OrdinalIgnoreCase);
            Assert.Contains("synop-csharp-diag-model", html);

            // Now record a failing grad check -> suite must flag HasCritical() == true
            double[] badGrad = { 99.0, -42.0 };
            GradCheckResult failGc = GradientChecker.CheckScalarGrad(
                x,
                badGrad,
                (ReadOnlySpan<double> p, out double v) =>
                {
                    v = 0.5 * (p[0] * p[0] + p[1] * p[1]);
                    return SynopStatus.Ok;
                },
                method: FiniteDiffMethod.Central2nd,
                eps: 1e-5).Unwrap();
            Assert.False(failGc.Info.Passed);

            suite.RecordGradCheck(102u, "broken_backward_op", failGc.Info).Unwrap();
            Assert.True(suite.HasCritical().Unwrap());

            // Also verify explicit Dispose releases the handle cleanly and is idempotent
            suite.Dispose();
            Assert.False(suite.IsValid);
            suite.Dispose();
        }
    }
}
