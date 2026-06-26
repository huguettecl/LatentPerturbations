#include "VaeModel.h"

// LibTorch headers are confined to this translation unit.
#include <torch/script.h>
#include <torch/torch.h>

//==============================================================================
/**
 * @brief Private LibTorch-backed implementation of VaeModel (PIMPL).
 */
class VaeModelImpl
{
public:
    torch::jit::script::Module encoder;   ///< Scripted image -> latent module.
    torch::jit::script::Module decoder;   ///< Scripted latent -> image module.
    bool          loaded { false };       ///< True once both modules loaded.
    torch::Device device { torch::kCPU };  ///< Active inference device.

    VaeModelImpl() = default;

    /**
     * @brief Pick the best available compute device.
     * @return MPS when the Metal backend is available, otherwise CPU.
     */
    static torch::Device pickDevice()
    {
       #if defined(__APPLE__)
        if (torch::hasMPS())
            return torch::Device(torch::kMPS);
       #endif
        return torch::Device(torch::kCPU);
    }

    /**
     * @brief Move both modules to the active device and run a warm-up pass.
     *
     * Relocates the float32 parameters/buffers to @c device, then validates the
     * pipeline with a tiny encode/decode at 64x64.  Returns @c false (without
     * throwing) if either step fails, so the caller can fall back to CPU.
     */
    bool moveToDeviceAndWarmUp()
    {
        try
        {
            encoder.to(device);
            decoder.to(device);

            torch::NoGradGuard noGrad;
            auto probe = torch::zeros({ 1, 3, 64, 64 }, torch::kFloat32).to(device);

            std::vector<torch::jit::IValue> encIn { probe };
            auto latent = encoder.forward(encIn).toTensor();

            std::vector<torch::jit::IValue> decIn { latent };
            decoder.forward(decIn);
        }
        catch (const std::exception&)
        {
            return false;
        }
        return true;
    }

    /**
     * @brief Convert a juce::Image to a normalised [1,3,H,W] float tensor.
     *
     * Pixels are read as RGB and mapped from [0,255] to [-1,1], matching the
     * preprocessing the Stable Diffusion VAE was trained with.
     */
    static torch::Tensor imageToTensor(const juce::Image& image)
    {
        const int h = image.getHeight();
        const int w = image.getWidth();
        const int plane = h * w;

        auto tensor = torch::empty({ 1, 3, h, w }, torch::kFloat32);
        float* base = tensor.data_ptr<float>();
        float* rCh = base;
        float* gCh = base + plane;
        float* bCh = base + 2 * plane;

        // Direct pixel-buffer access (no per-pixel Colour allocation) for the
        // two common formats; fall back to the slow path for anything else.
        const juce::Image::BitmapData bmp(image, juce::Image::BitmapData::readOnly);
        const auto fmt = bmp.pixelFormat;

        constexpr float kInv = 1.0f / 127.5f;
        for (int y = 0; y < h; ++y)
        {
            const juce::uint8* line = bmp.getLinePointer(y);
            float* rRow = rCh + y * w;
            float* gRow = gCh + y * w;
            float* bRow = bCh + y * w;

            for (int x = 0; x < w; ++x)
            {
                const juce::uint8* p = line + x * bmp.pixelStride;
                juce::uint8 r, g, b;

                if (fmt == juce::Image::ARGB)
                {
                    auto* px = reinterpret_cast<const juce::PixelARGB*>(p);
                    r = px->getRed(); g = px->getGreen(); b = px->getBlue();
                }
                else if (fmt == juce::Image::RGB)
                {
                    auto* px = reinterpret_cast<const juce::PixelRGB*>(p);
                    r = px->getRed(); g = px->getGreen(); b = px->getBlue();
                }
                else
                {
                    const juce::Colour c = bmp.getPixelColour(x, y);
                    r = c.getRed(); g = c.getGreen(); b = c.getBlue();
                }

                rRow[x] = r * kInv - 1.0f;
                gRow[x] = g * kInv - 1.0f;
                bRow[x] = b * kInv - 1.0f;
            }
        }
        return tensor;
    }

    /**
     * @brief Convert a decoder output [1,3,H,W] tensor (in [-1,1]) to an image.
     */
    static juce::Image tensorToImage(const torch::Tensor& chw)
    {
        // Ensure contiguous float CPU tensor of shape [1,3,H,W].
        auto t = chw.detach().to(torch::kCPU).contiguous();
        const int h = static_cast<int>(t.size(2));
        const int w = static_cast<int>(t.size(3));
        const int plane = h * w;

        const float* base = t.data_ptr<float>();
        const float* rCh = base;
        const float* gCh = base + plane;
        const float* bCh = base + 2 * plane;

        juce::Image image(juce::Image::ARGB, w, h, false);
        juce::Image::BitmapData bmp(image, juce::Image::BitmapData::writeOnly);

        auto toByte = [](float v) -> juce::uint8
        {
            const float mapped = (v * 0.5f + 0.5f) * 255.0f;     // [-1,1] -> [0,255]
            return static_cast<juce::uint8>(juce::jlimit(0.0f, 255.0f, mapped));
        };

        for (int y = 0; y < h; ++y)
        {
            juce::uint8* line = bmp.getLinePointer(y);
            const float* rRow = rCh + y * w;
            const float* gRow = gCh + y * w;
            const float* bRow = bCh + y * w;

            for (int x = 0; x < w; ++x)
            {
                auto* px = reinterpret_cast<juce::PixelARGB*>(line + x * bmp.pixelStride);
                px->setARGB(255, toByte(rRow[x]), toByte(gRow[x]), toByte(bRow[x]));
            }
        }
        return image;
    }
};

//==============================================================================
VaeModel::VaeModel() : impl_(std::make_unique<VaeModelImpl>()) {}
VaeModel::~VaeModel() = default;

bool VaeModel::load(const juce::File& encoderFile,
                    const juce::File& decoderFile,
                    juce::String& errorMessage)
{
    if (! encoderFile.existsAsFile())
    {
        errorMessage = "Encoder file not found: " + encoderFile.getFullPathName();
        return false;
    }
    if (! decoderFile.existsAsFile())
    {
        errorMessage = "Decoder file not found: " + decoderFile.getFullPathName();
        return false;
    }

    // Always deserialise on CPU first.  Loading directly onto MPS would also
    // try to move any float64 scalar constants baked into the traced graph onto
    // the device, which MPS rejects ("cannot convert MPS tensor to float64").
    // Moving the modules afterwards relocates only the float32 parameters and
    // buffers, leaving graph constants as CPU wrapped-number scalars.
    try
    {
        const auto encStr = encoderFile.getFullPathName().toStdString();
        const auto decStr = decoderFile.getFullPathName().toStdString();
        impl_->encoder = torch::jit::load(encStr);
        impl_->decoder = torch::jit::load(decStr);
        impl_->encoder.eval();
        impl_->decoder.eval();
    }
    catch (const c10::Error& e)
    {
        errorMessage = "LibTorch failed to load the model: "
                     + juce::String(e.what_without_backtrace());
        impl_->loaded = false;
        return false;
    }
    catch (const std::exception& e)
    {
        errorMessage = "Failed to load the model: " + juce::String(e.what());
        impl_->loaded = false;
        return false;
    }

    // Try the preferred device (MPS); if a warm-up pass fails for any reason,
    // fall back to CPU so the application always remains usable.
    impl_->device = VaeModelImpl::pickDevice();
    if (! impl_->moveToDeviceAndWarmUp())
    {
        impl_->device = torch::Device(torch::kCPU);
        if (! impl_->moveToDeviceAndWarmUp())
        {
            errorMessage = "Model loaded but failed a warm-up inference pass on "
                           "both MPS and CPU.";
            impl_->loaded = false;
            return false;
        }
    }

    impl_->loaded = true;
    return true;
}

bool VaeModel::isLoaded() const noexcept
{
    return impl_->loaded;
}

juce::String VaeModel::getDeviceName() const
{
    switch (impl_->device.type())
    {
        case torch::kMPS: return "MPS";
        case torch::kCUDA: return "CUDA";
        default: return "CPU";
    }
}

bool VaeModel::encode(const juce::Image& image, Latent& out)
{
    if (! impl_->loaded || ! image.isValid())
        return false;

    try
    {
        torch::NoGradGuard noGrad;

        auto input = VaeModelImpl::imageToTensor(image).to(impl_->device);

        std::vector<torch::jit::IValue> inputs { input };
        auto latent = impl_->encoder.forward(inputs).toTensor()
                          .detach().to(torch::kCPU).contiguous();

        out.channels = static_cast<int>(latent.size(1));
        out.height   = static_cast<int>(latent.size(2));
        out.width    = static_cast<int>(latent.size(3));
        out.data.resize(static_cast<size_t>(out.numElements()));

        std::memcpy(out.data.data(), latent.data_ptr<float>(),
                    out.data.size() * sizeof(float));
    }
    catch (const std::exception&)
    {
        return false;
    }

    return out.isValid();
}

bool VaeModel::decode(const Latent& latent, juce::Image& out)
{
    if (! impl_->loaded || ! latent.isValid())
        return false;

    try
    {
        torch::NoGradGuard noGrad;

        auto t = torch::from_blob(
            const_cast<float*>(latent.data.data()),
            { 1, latent.channels, latent.height, latent.width },
            torch::kFloat32).clone().to(impl_->device);

        std::vector<torch::jit::IValue> inputs { t };
        auto image = impl_->decoder.forward(inputs).toTensor();

        out = VaeModelImpl::tensorToImage(image);
    }
    catch (const std::exception&)
    {
        return false;
    }

    return out.isValid();
}
