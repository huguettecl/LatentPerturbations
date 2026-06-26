#pragma once
#include <JuceHeader.h>
#include "VideoEngine.h"

//==============================================================================
/**
 * @brief Audio processor for the Latent Perturbations plugin.
 *
 * The plugin is fundamentally a real-time *image* effect: a pretrained VAE
 * encodes a loaded image into a latent space which is perturbed by a webcam
 * feed (also VAE-encoded) and decoded back to an image in real time.  Audio is
 * passed through untouched — the AudioProcessor exists only to provide the
 * standard JUCE plugin/standalone scaffolding and to host the persistent
 * VideoEngine and parameter state.
 *
 * All processing parameters live in an AudioProcessorValueTreeState so they are
 * automatable and persist with the host session.
 */
class LatentPerturbationsAudioProcessor : public juce::AudioProcessor
{
public:
    LatentPerturbationsAudioProcessor();
    ~LatentPerturbationsAudioProcessor() override;

    //==========================================================================
    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;

    /** @brief Audio passthrough: the plugin does not modify audio. */
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    //==========================================================================
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    //==========================================================================
    const juce::String getName() const override { return JucePlugin_Name; }
    bool  acceptsMidi()  const override { return false; }
    bool  producesMidi() const override { return false; }
    bool  isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    //==========================================================================
    int  getNumPrograms()    override { return 1; }
    int  getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    //==========================================================================
    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    //==========================================================================
    /** @brief Plugin parameters (mode, strength, resolution, seed). */
    juce::AudioProcessorValueTreeState apvts;

    /** @brief The real-time VAE perturbation engine shared with the editor. */
    VideoEngine& getEngine() noexcept { return engine_; }

    /**
     * @brief Attempt to load the VAE model from the default search locations.
     *
     * Search order: a previously remembered directory, then @c LATENT_VAE_DIR,
     * then a @c models folder next to the executable, then
     * @c ~/Documents/LatentPerturbations/models.
     *
     * @param errorMessage Populated with a reason on failure.
     * @return @c true if a model was found and loaded.
     */
    bool loadDefaultModel(juce::String& errorMessage);

    /**
     * @brief Load the VAE model from a specific directory.
     *
     * The directory must contain @c encoder.pt and @c decoder.pt.  On success
     * the directory is remembered so it loads automatically next time.
     *
     * @param dir          Directory containing the TorchScript model files.
     * @param errorMessage Populated with a reason on failure.
     * @return @c true on success.
     */
    bool loadModelFromDir(const juce::File& dir, juce::String& errorMessage);

    /** @brief Push the current APVTS parameter values into the engine. */
    void syncEngineParameters();

private:
    VideoEngine engine_;

    /** @brief Persistent user settings (e.g. the remembered model directory). */
    juce::ApplicationProperties appProperties_;

    /** @brief Build the APVTS parameter layout. */
    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(LatentPerturbationsAudioProcessor)
};
