#if UNITY_5_3_OR_NEWER
using UnityEngine;
using SynOP.Core;
using SynOP.Unity;

namespace SynOP.Examples
{
    /// <summary>
    /// 게임 프레임 중 GC 할당 없이 Texture2D를 SynOP 텐서로 변환해 추론하는 예제 MonoBehaviour.
    /// - 전제: inputTexture 임포트 설정에서 Read/Write Enabled 활성화.
    /// </summary>
    public class SynopTextureClassifier : MonoBehaviour
    {
        [SerializeField] private Texture2D inputTexture;
        [SerializeField] private bool flipVertical = true;

        private float[] _scratchBuffer;

        private void Awake()
        {
            if (inputTexture == null)
            {
                Debug.LogError("[SynOP] inputTexture is not assigned.");
                enabled = false;
                return;
            }
            int pixels = inputTexture.width * inputTexture.height;
            _scratchBuffer = new float[pixels * 3];
        }

        public void RunFrameInference()
        {
            if (inputTexture == null || _scratchBuffer == null)
            {
                return;
            }

            var inputRes = MediaInterop.Texture2DToNchwF32(inputTexture, _scratchBuffer, flipVertical);
            if (!inputRes.IsOk)
            {
                Debug.LogWarning($"[SynOP] Input conversion rejected: {inputRes.Error.Message}");
                return;
            }

            // 스코프 종료 시 네이티브 Rust 메모리를 즉시 해제합니다.
            using Tensor input = inputRes.Value;
            Debug.Log($"[SynOP] Ready NCHW input tensor: numel={input.Numel}");
        }
    }
}
#endif
