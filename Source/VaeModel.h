#pragma once
#include <JuceHeader.h>
#include <memory>
#include <vector>

//==============================================================================
/**
 * @brief Plain, framework-agnostic representation of a VAE latent tensor.
 *
 * The latent produced by the Stable Diffusion style autoencoder is a small
 * dense tensor of shape [channels, height, width] (batch dimension 1 is
 * implied).  Keeping it as a flat @c std::vector<float> lets the perturbation
 * code stay completely free of any LibTorch dependency, so the heavy torch
 * headers remain confined to VaeModel.cpp.
 *
 * Element @c (c, y, x) is stored at index @c ((c * height) + y) * width + x.
 */
struct Latent
{
    std::vector<float> data;     ///< Row-major channel-major latent samples.
    int channels { 0 };          ///< Number of latent feature channels.
    int height   { 0 };          ///< Latent spatial height (image height / 8).
    int width    { 0 };          ///< Latent spatial width  (image width  / 8).

    /** @brief Total number of scalar elements (channels * height * width). */
    int numElements() const noexcept { return channels * height * width; }

    /** @brief True when the latent holds a correctly-sized data buffer. */
    bool isValid() const noexcept
    {
        return channels > 0 && height > 0 && width > 0
            && static_cast<int>(data.size()) == numElements();
    }
};

// Forward declaration of the LibTorch-heavy implementation (PIMPL idiom) so
// torch headers never leak into the JUCE translation units.
class VaeModelImpl;

//==============================================================================
/**
 * @brief Wrapper around a pretrained, TorchScript-exported VAE vision model.
 *
 * Loads two TorchScript modules — an encoder that maps an RGB image to a
 * deterministic latent (the posterior mean) and a decoder that maps a latent
 * back to an RGB image.  Inference runs on Apple's Metal (MPS) backend when
 * available, falling back to CPU otherwise.
 *
 * All LibTorch types are hidden behind a PIMPL so the rest of the application
 * only deals with @c juce::Image and @c Latent.
 */
class VaeModel
{
public:
    VaeModel();
    ~VaeModel();

    /**
     * @brief Load the TorchScript encoder and decoder modules from disk.
     *
     * @param encoderFile  Path to the scripted encoder (e.g. @c encoder.pt).
     * @param decoderFile  Path to the scripted decoder (e.g. @c decoder.pt).
     * @param errorMessage Populated with a human-readable reason on failure.
     * @return @c true on success, @c false otherwise.
     */
    bool load(const juce::File& encoderFile,
              const juce::File& decoderFile,
              juce::String& errorMessage);

    /** @brief True once both modules have been loaded successfully. */
    bool isLoaded() const noexcept;

    /** @brief Human-readable name of the active compute device (e.g. "MPS"). */
    juce::String getDeviceName() const;

    /**
     * @brief Encode an RGB image into a latent tensor.
     *
     * The image is converted to a normalised [-1, 1] NCHW tensor, moved to the
     * active device, and passed through the encoder.  The resulting latent is
     * copied back to host memory.
     *
     * @param image Source image (any size; encoded at its current dimensions).
     * @param out   Receives the encoded latent on success.
     * @return @c true on success.
     */
    bool encode(const juce::Image& image, Latent& out);

    /**
     * @brief Decode a latent tensor back into an RGB image.
     *
     * @param latent Latent previously produced by encode() (or perturbed).
     * @param out    Receives the decoded image on success.
     * @return @c true on success.
     */
    bool decode(const Latent& latent, juce::Image& out);

private:
    std::unique_ptr<VaeModelImpl> impl_;

    VaeModel(const VaeModel&) = delete;
    VaeModel& operator=(const VaeModel&) = delete;
};
