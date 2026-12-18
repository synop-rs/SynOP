package rs.synop.translate;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeTranslate;

/**
 * Live Central Hub model certification result mirroring C99 {@code SynopHubCertSummary}
 * (32 bytes, align 8) plus optional full RFC 8259 JSON report.
 */
public record HubCertResult(
        boolean certified,
        boolean allFinite,
        boolean gradCheckPassed,
        boolean normHasCritical,
        long dimsTestedCount,
        double gradMaxRelErr,
        String reportJson) {

    public HubCertResult {
        reportJson = reportJson == null ? "" : reportJson;
    }

    static HubCertResult readFrom(MemorySegment seg, String reportJson) {
        return new HubCertResult(
                ((int) NativeTranslate.VH_CERT_CERTIFIED.get(seg, 0L)) != 0,
                ((int) NativeTranslate.VH_CERT_ALL_FINITE.get(seg, 0L)) != 0,
                ((int) NativeTranslate.VH_CERT_GRAD_CHECK_PASSED.get(seg, 0L)) != 0,
                ((int) NativeTranslate.VH_CERT_NORM_HAS_CRITICAL.get(seg, 0L)) != 0,
                (long) NativeTranslate.VH_CERT_DIMS_TESTED_COUNT.get(seg, 0L),
                (double) NativeTranslate.VH_CERT_GRAD_MAX_REL_ERR.get(seg, 0L),
                reportJson);
    }
}
