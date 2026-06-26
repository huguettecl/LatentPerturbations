#include "VideoEngine.h"

//==============================================================================
VideoEngine::VideoEngine() : juce::Thread("VaePerturbationEngine") {}

VideoEngine::~VideoEngine()
{
    stopThread(2000);
}

//==============================================================================
bool VideoEngine::loadModel(const juce::File& encoderFile,
                            const juce::File& decoderFile,
                            juce::String& errorMessage)
{
    const bool ok = vae_.load(encoderFile, decoderFile, errorMessage);
    modelLoaded_.store(ok);

    if (ok && ! isThreadRunning())
        startThread(juce::Thread::Priority::normal);

    return ok;
}

//==============================================================================
void VideoEngine::setSourceImage(const juce::Image& image)
{
    const juce::ScopedLock sl(sourceLock_);
    sourceImage_ = image;
    sourceDirty_ = true;
}

void VideoEngine::pushWebcamFrame(const juce::Image& frame)
{
    const juce::ScopedLock sl(webcamLock_);
    webcamFrame_ = frame;
    haveWebcamFrame_.store(true);
    webcamFrameCount_.fetch_add(1);
}

juce::Image VideoEngine::getOutputImage() const
{
    const juce::ScopedLock sl(outputLock_);
    return outputImage_;
}

//==============================================================================
juce::Image VideoEngine::toWorkingSize(const juce::Image& src, int res)
{
    if (! src.isValid())
        return {};

    if (src.getWidth() == res && src.getHeight() == res)
        return src;

    // Low-quality resampling is plenty for a webcam-driven real-time preview
    // and is markedly faster than the high-quality path.
    return src.rescaled(res, res, juce::Graphics::lowResamplingQuality);
}

//==============================================================================
void VideoEngine::run()
{
    // State of the previous iteration, used to skip redundant recomputation
    // when neither a new webcam frame nor any parameter has changed.
    int   lastFrame    = -1;
    int   lastMode     = -1;
    int   lastSeed     = -1;
    int   lastRes      = -1;
    float lastStrength = -1.0f;
    bool  lastUseCam   = false;
    bool  hasOutput    = false;

    while (! threadShouldExit())
    {
        const auto t0 = juce::Time::getMillisecondCounterHiRes();

        const int   res      = resolution_.load();
        const auto  mode     = static_cast<PerturbMode>(mode_.load());
        const float strength = strength_.load();
        const int   seed     = seed_.load();
        const bool  useCam   = webcamEnabled_.load();
        const int   frame    = webcamFrameCount_.load();

        // --- (Re)encode the source image when needed ---------------------
        juce::Image sourceCopy;
        bool        needEncode = false;
        {
            const juce::ScopedLock sl(sourceLock_);
            if (sourceImage_.isValid()
                && (sourceDirty_ || encodedResolution_ != res))
            {
                sourceCopy   = sourceImage_;
                needEncode   = true;
                sourceDirty_ = false;
            }
        }

        if (needEncode)
        {
            const auto sized = toWorkingSize(sourceCopy, res);
            if (vae_.encode(sized, mediaLatent_))
                encodedResolution_ = res;
        }

        if (! mediaLatent_.isValid())
        {
            wait(10);
            continue;
        }

        // Skip the heavy encode/decode when nothing relevant changed.
        const bool changed = needEncode
            || ! hasOutput
            || frame    != lastFrame
            || lastMode != static_cast<int>(mode)
            || lastSeed != seed
            || lastRes  != res
            || lastStrength != strength
            || lastUseCam   != useCam;

        if (! changed)
        {
            wait(5);
            continue;
        }

        lastFrame    = frame;
        lastMode     = static_cast<int>(mode);
        lastSeed     = seed;
        lastRes      = res;
        lastStrength = strength;
        lastUseCam   = useCam;

        // --- Encode webcam frame and perturb -----------------------------
        Latent outputLatent = mediaLatent_;

        if (useCam && haveWebcamFrame_.load())
        {
            juce::Image camCopy;
            {
                const juce::ScopedLock sl(webcamLock_);
                camCopy = webcamFrame_;
            }

            const auto camSized = toWorkingSize(camCopy, res);
            Latent camLatent;
            if (vae_.encode(camSized, camLatent))
            {
                mapping_.regenerate(seed, camLatent.channels,
                                    camLatent.height, camLatent.width);
                const Latent mapped = mapping_.apply(camLatent);
                outputLatent = combineLatents(mediaLatent_, mapped, mode, strength);
            }
        }

        // --- Decode and publish ------------------------------------------
        juce::Image decoded;
        if (vae_.decode(outputLatent, decoded))
        {
            const juce::ScopedLock sl(outputLock_);
            outputImage_ = decoded;
            hasOutput = true;
        }

        // --- FPS measurement ---------------------------------------------
        const auto t1 = juce::Time::getMillisecondCounterHiRes();
        const double dt = t1 - t0;
        if (dt > 0.0)
        {
            const double inst = 1000.0 / dt;
            // Exponential moving average to smooth the displayed value.
            const double prev = fps_.load();
            fps_.store(prev <= 0.0 ? inst : prev * 0.9 + inst * 0.1);
        }
    }
}
