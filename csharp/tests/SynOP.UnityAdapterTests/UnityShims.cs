using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

// ============================================================================
// Minimal Test-Only Unity API Shims (Strictly Scoped to SynOP.UnityAdapterTests)
// Matches Unity 2022.3 LTS / Unity.Collections / UnityEngine / AOT signatures.
// ============================================================================

namespace AOT
{
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class MonoPInvokeCallbackAttribute : Attribute
    {
        public Type DelegateType { get; }

        public MonoPInvokeCallbackAttribute(Type type)
        {
            DelegateType = type;
        }
    }
}

namespace Unity.Collections
{
    public enum Allocator
    {
        Invalid = 0,
        None = 1,
        Temp = 2,
        TempJob = 3,
        Persistent = 4,
    }

    public unsafe struct NativeArray<T> : IDisposable where T : unmanaged
    {
        private void* _buffer;
        private int _length;
        private bool _ownsMemory;

        public NativeArray(int length, Allocator allocator)
        {
            if (length < 0) throw new ArgumentOutOfRangeException(nameof(length));
            if (allocator == Allocator.Invalid) throw new ArgumentException("Invalid allocator", nameof(allocator));

            _length = length;
            _ownsMemory = true;
            int bytes = checked(Math.Max(1, length) * Unsafe.SizeOf<T>());
            _buffer = (void*)Marshal.AllocHGlobal(bytes);
            Unsafe.InitBlock(_buffer, 0, (uint)bytes);
        }

        public NativeArray(T[] array, Allocator allocator)
            : this(array != null ? array.Length : throw new ArgumentNullException(nameof(array)), allocator)
        {
            CopyFrom(array);
        }

        internal NativeArray(void* existingPtr, int length, bool ownsMemory)
        {
            _buffer = existingPtr;
            _length = length;
            _ownsMemory = ownsMemory;
        }

        public int Length => _length;
        public bool IsCreated => _buffer != null;
        internal void* RawPtr => _buffer;

        public T this[int index]
        {
            get
            {
                if (_buffer == null) throw new ObjectDisposedException(nameof(NativeArray<T>));
                if ((uint)index >= (uint)_length) throw new IndexOutOfRangeException();
                return ((T*)_buffer)[index];
            }
            set
            {
                if (_buffer == null) throw new ObjectDisposedException(nameof(NativeArray<T>));
                if ((uint)index >= (uint)_length) throw new IndexOutOfRangeException();
                ((T*)_buffer)[index] = value;
            }
        }

        public void CopyFrom(T[] array)
        {
            if (_buffer == null) throw new ObjectDisposedException(nameof(NativeArray<T>));
            if (array == null) throw new ArgumentNullException(nameof(array));
            if (array.Length != _length) throw new ArgumentException("Array length mismatch", nameof(array));
            for (int i = 0; i < _length; i++)
            {
                ((T*)_buffer)[i] = array[i];
            }
        }

        public T[] ToArray()
        {
            if (_buffer == null) throw new ObjectDisposedException(nameof(NativeArray<T>));
            T[] result = new T[_length];
            for (int i = 0; i < _length; i++)
            {
                result[i] = ((T*)_buffer)[i];
            }
            return result;
        }

        public void Dispose()
        {
            if (_buffer != null && _ownsMemory)
            {
                Marshal.FreeHGlobal((IntPtr)_buffer);
            }
            _buffer = null;
            _length = 0;
            _ownsMemory = false;
        }
    }
}

namespace Unity.Collections.LowLevel.Unsafe
{
    using Unity.Collections;

    public static unsafe class NativeArrayUnsafeUtility
    {
        public static void* GetUnsafePtr<T>(NativeArray<T> nativeArray) where T : unmanaged
        {
            return nativeArray.RawPtr;
        }

        public static void* GetUnsafeReadOnlyPtr<T>(NativeArray<T> nativeArray) where T : unmanaged
        {
            return nativeArray.RawPtr;
        }

        public static NativeArray<T> ConvertExistingDataToNativeArray<T>(
            void* dataPointer,
            int length,
            Allocator allocator) where T : unmanaged
        {
            return new NativeArray<T>(dataPointer, length, ownsMemory: false);
        }
    }
}

namespace UnityEngine
{
    using Unity.Collections;
    using Unity.Collections.LowLevel.Unsafe;

    [StructLayout(LayoutKind.Sequential)]
    public struct Color32
    {
        public byte r;
        public byte g;
        public byte b;
        public byte a;

        public Color32(byte r, byte g, byte b, byte a)
        {
            this.r = r;
            this.g = g;
            this.b = b;
            this.a = a;
        }
    }

    public sealed class Texture2D : IDisposable
    {
        private NativeArray<Color32> _pixels;

        public int width { get; }
        public int height { get; }

        public Texture2D(int width, int height)
        {
            this.width = width;
            this.height = height;
            int count = (width > 0 && height > 0) ? checked(width * height) : 0;
            _pixels = count > 0 ? new NativeArray<Color32>(count, Allocator.Persistent) : default;
        }

        public void SetPixels32(Color32[] colors)
        {
            _pixels.CopyFrom(colors);
        }

        public unsafe NativeArray<T> GetRawTextureData<T>() where T : unmanaged
        {
            if (!_pixels.IsCreated)
            {
                return default;
            }
            int totalBytes = checked(_pixels.Length * Unsafe.SizeOf<Color32>());
            int outLen = totalBytes / Unsafe.SizeOf<T>();
            void* ptr = NativeArrayUnsafeUtility.GetUnsafePtr(_pixels);
            return NativeArrayUnsafeUtility.ConvertExistingDataToNativeArray<T>(ptr, outLen, Allocator.None);
        }

        public void Dispose()
        {
            if (_pixels.IsCreated)
            {
                _pixels.Dispose();
            }
        }
    }

    public sealed class AudioClip
    {
        private readonly float[] _data;

        public string name { get; }
        public int samples { get; }
        public int channels { get; }
        public int frequency { get; }

        private AudioClip(string name, int lengthSamples, int channels, int frequency)
        {
            this.name = name;
            samples = lengthSamples;
            this.channels = channels;
            this.frequency = frequency;
            int total = (lengthSamples > 0 && channels > 0) ? checked(lengthSamples * channels) : 0;
            _data = total > 0 ? new float[total] : Array.Empty<float>();
        }

        public static AudioClip Create(string name, int lengthSamples, int channels, int frequency, bool stream)
        {
            return new AudioClip(name, lengthSamples, channels, frequency);
        }

        public bool SetData(float[] data, int offsetSamples)
        {
            if (data == null || offsetSamples < 0) return false;
            int start = checked(offsetSamples * channels);
            if (start + data.Length > _data.Length) return false;
            Array.Copy(data, 0, _data, start, data.Length);
            return true;
        }

        public bool GetData(float[] data, int offsetSamples)
        {
            if (data == null || offsetSamples < 0 || _data.Length == 0) return false;
            int start = checked(offsetSamples * channels);
            if (start >= _data.Length) return false;
            int toCopy = Math.Min(data.Length, _data.Length - start);
            Array.Copy(_data, start, data, 0, toCopy);
            return true;
        }
    }

    public static class Mathf
    {
        public const float Deg2Rad = (float)(Math.PI / 180.0);
        public const float Rad2Deg = (float)(180.0 / Math.PI);

        public static float Tan(float f) => (float)Math.Tan(f);
        public static float Sin(float f) => (float)Math.Sin(f);
        public static float Cos(float f) => (float)Math.Cos(f);
        public static float Sqrt(float f) => (float)Math.Sqrt(f);
    }

    public struct Vector3
    {
        public float x;
        public float y;
        public float z;

        public Vector3(float x, float y, float z)
        {
            this.x = x;
            this.y = y;
            this.z = z;
        }

        public static Vector3 zero => new Vector3(0f, 0f, 0f);
        public static Vector3 one => new Vector3(1f, 1f, 1f);
    }

    public struct Quaternion
    {
        public float x;
        public float y;
        public float z;
        public float w;

        public Quaternion(float x, float y, float z, float w)
        {
            this.x = x;
            this.y = y;
            this.z = z;
            this.w = w;
        }

        public static Quaternion identity => new Quaternion(0f, 0f, 0f, 1f);
    }

    public struct Matrix4x4
    {
        public float m00, m10, m20, m30;
        public float m01, m11, m21, m31;
        public float m02, m12, m22, m32;
        public float m03, m13, m23, m33;

        public static Matrix4x4 identity => new Matrix4x4
        {
            m00 = 1f, m11 = 1f, m22 = 1f, m33 = 1f,
        };
    }

    public class Transform
    {
        public Vector3 position { get; set; } = Vector3.zero;
        public Quaternion rotation { get; set; } = Quaternion.identity;
    }

    public class Camera
    {
        public float fieldOfView { get; set; } = 60f;
        public Transform transform { get; } = new Transform();

        /// <summary>
        /// Defaults to Unity's OpenGL view matrix for an identity camera at origin looking along +Z:
        /// diag(1, 1, -1, 1).
        /// </summary>
        public Matrix4x4 worldToCameraMatrix { get; set; } = new Matrix4x4
        {
            m00 = 1f,
            m11 = 1f,
            m22 = -1f,
            m33 = 1f,
        };
    }

    public class MonoBehaviour
    {
    }

    [AttributeUsage(AttributeTargets.Field)]
    public sealed class SerializeField : Attribute
    {
    }
}
