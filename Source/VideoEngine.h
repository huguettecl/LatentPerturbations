#pragma once
#include <JuceHeader.h>
#include "VaeModel.h"
#include "LatentPerturbation.h"
#include <atomic>

//==============================================================================
/**
 * @brief Background worker that runs the real-time VAE perturbation pipeline.
 *
 * The engine owns the VAE model and runs a dedicated thread so that the
 * (potentially expensive) encode/perturb/decode loop never blocks the GUI or
 * audio threads.  The data flow each iteration is:
 *
 *   1. (Re)encode the loaded source image to a latent when it or the working
 *      resolution changes.
 *   2. Encode the most recent webcam frame to a latent.
 *   3. Pass the webcam latent through the reseedable RandomMapping.
 *   4. Combine it with the media latent according to the current mode/strength.
 *   5. Decode the result and publish it as the output image.
 *
 * The GUI feeds webcam frames in via pushWebcamFrame() and polls the latest
 * result via getOutputImage().  All shared state is guarded by lightweight
 * locks or atomics.
 */
class VideoEngine : private juce::Thread
{
public:
    VideoEngine();
    ~VideoEngine() override;

    //==========================================================================
    /**
     * @brief Load the TorchScript VAE encoder/decoder modules.
     * @param encoderFile  Scripted encoder file.
     * @param decoderFile  Scripted decoder file.
     * @param errorMessage Populated with a reason on failure.
     * @return @c true on success.
     */
    bool loadModel(const juce::File& encoderFile,
                   const juce::File& decoderFile,
                   juce::String& errorMessage);

    /** @brief True once the model is loaded and the worker is running. */
    bool isModelLoaded() const noexcept { return modelLoaded_.load(); }

    /** @brief Name of the active compute device (e.g. "MPS"). */
    juce::String getDeviceName() const { return vae_.getDeviceName(); }

    //==========================================================================
    /** @brief Set the source image to perturb (thread-safe). */
    void setSourceImage(const juce::Image& image);

    /** @brief Provide the latest webcam frame (thread-safe, called per frame). */
    void pushWebcamFrame(const juce::Image& frame);

    /** @brief Copy the most recently produced output image (thread-safe). */
    juce::Image getOutputImage() const;

    //==========================================================================
    /** @brief Set the working square resolution (latent encode size). */
    void setResolution(int pixels) noexcept           { resolution_.store(pixels); }
    /** @brief Select the latent combination mode. */
    void setMode(PerturbMode mode) noexcept           { mode_.store(static_cast<int>(mode)); }
    /** @brief Set the perturbation strength / blend amount in [0, 1]. */
    void setStrength(float strength) noexcept         { strength_.store(strength); }
    /** @brief Set the random-mapping seed (reseed). */
    void setSeed(int seed) noexcept                   { seed_.store(seed); }
    /** @brief Enable/disable webcam perturbation (off = passthrough). */
    void setWebcamEnabled(bool enabled) noexcept      { webcamEnabled_.store(enabled); }

    //==========================================================================
    /** @brief Most recent measured pipeline throughput in frames per second. */
    double getFps() const noexcept { return fps_.load(); }
    /** @brief True if a webcam frame has been received since the last reset. */
    bool   hasWebcamFrame() const noexcept { return haveWebcamFrame_.load(); }

private:
    void run() override;

    /** @brief Rescale an image to the working square resolution. */
    static juce::Image toWorkingSize(const juce::Image& src, int res);

    //==========================================================================
    VaeModel       vae_;
    RandomMapping  mapping_;

    std::atomic<bool> modelLoaded_   { false };

    // --- Source image (message thread writes, worker reads) ---
    juce::CriticalSection sourceLock_;
    juce::Image           sourceImage_;
    bool                  sourceDirty_ { false };

    // --- Webcam frame (message thread writes, worker reads) ---
    juce::CriticalSection webcamLock_;
    juce::Image           webcamFrame_;
    std::atomic<bool>     haveWebcamFrame_ { false };
    std::atomic<int>      webcamFrameCount_ { 0 };  ///< Bumped on each new frame.

    // --- Output image (worker writes, message thread reads) ---
    juce::CriticalSection outputLock_;
    juce::Image           outputImage_;

    // --- Live parameters ---
    std::atomic<int>   resolution_    { 512 };
    std::atomic<int>   mode_          { static_cast<int>(PerturbMode::Lerp) };
    std::atomic<float> strength_      { 0.5f };
    std::atomic<int>   seed_          { 1 };
    std::atomic<bool>  webcamEnabled_ { true };
    std::atomic<double> fps_          { 0.0 };

    // --- Worker-local cached state ---
    Latent mediaLatent_;
    int    encodedResolution_ { -1 };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(VideoEngine)
};
