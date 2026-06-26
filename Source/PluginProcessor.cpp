#include "PluginProcessor.h"
#include "PluginEditor.h"

//==============================================================================
namespace
{
    /** @brief Selectable working resolutions (square, multiples of 8). */
    const juce::Array<int> kResolutions { 128, 256, 384, 512, 768 };

    /** @brief Build the resolution choice labels (e.g. "512 x 512"). */
    juce::StringArray resolutionChoices()
    {
        juce::StringArray s;
        for (int r : kResolutions)
            s.add(juce::String(r) + " x " + juce::String(r));
        return s;
    }
}

//==============================================================================
LatentPerturbationsAudioProcessor::LatentPerturbationsAudioProcessor()
    : AudioProcessor(BusesProperties()
                         .withInput ("Input",  juce::AudioChannelSet::stereo(), true)
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts(*this, nullptr, "LATENT_STATE", createParameterLayout())
{
    juce::PropertiesFile::Options options;
    options.applicationName     = "LatentPerturbations";
    options.filenameSuffix      = ".settings";
    options.folderName          = "LatentPerturbations";
    options.osxLibrarySubFolder = "Application Support";
    appProperties_.setStorageParameters(options);

    syncEngineParameters();
}

LatentPerturbationsAudioProcessor::~LatentPerturbationsAudioProcessor() = default;

//==============================================================================
juce::AudioProcessorValueTreeState::ParameterLayout
LatentPerturbationsAudioProcessor::createParameterLayout()
{
    using namespace juce;
    std::vector<std::unique_ptr<RangedAudioParameter>> params;

    // Indices map directly onto PerturbMode.
    params.push_back(std::make_unique<AudioParameterChoice>(
        ParameterID{ "mode", 1 }, "Mode",
        StringArray{ "Additive", "Lerp", "Element-wise" }, 1));

    params.push_back(std::make_unique<AudioParameterFloat>(
        ParameterID{ "strength", 1 }, "Strength",
        NormalisableRange<float>(0.0f, 1.0f, 0.001f), 0.5f));

    params.push_back(std::make_unique<AudioParameterChoice>(
        ParameterID{ "resolution", 1 }, "Resolution",
        resolutionChoices(), 3));   // default index 3 -> 512

    params.push_back(std::make_unique<AudioParameterInt>(
        ParameterID{ "seed", 1 }, "Seed", 0, 99999, 1));

    params.push_back(std::make_unique<AudioParameterBool>(
        ParameterID{ "webcam", 1 }, "Webcam", true));

    return { params.begin(), params.end() };
}

//==============================================================================
void LatentPerturbationsAudioProcessor::syncEngineParameters()
{
    const int   modeIdx = static_cast<int>(*apvts.getRawParameterValue("mode"));
    const float strength = *apvts.getRawParameterValue("strength");
    const int   resIdx  = static_cast<int>(*apvts.getRawParameterValue("resolution"));
    const int   seed    = static_cast<int>(*apvts.getRawParameterValue("seed"));
    const bool  webcam  = *apvts.getRawParameterValue("webcam") >= 0.5f;

    engine_.setMode(static_cast<PerturbMode>(modeIdx));
    engine_.setStrength(strength);
    engine_.setSeed(seed);
    engine_.setWebcamEnabled(webcam);

    const int clampedIdx = juce::jlimit(0, kResolutions.size() - 1, resIdx);
    engine_.setResolution(kResolutions[clampedIdx]);
}

//==============================================================================
bool LatentPerturbationsAudioProcessor::loadDefaultModel(juce::String& errorMessage)
{
    // Candidate directories searched, in order, for encoder.pt + decoder.pt.
    juce::Array<juce::File> dirs;

    // 1. A directory the user previously picked via "Load Model…".
    if (auto* settings = appProperties_.getUserSettings())
    {
        const auto remembered = settings->getValue("modelDir");
        if (remembered.isNotEmpty())
            dirs.add(juce::File(remembered));
    }

    // 2. Environment override.
    if (auto env = juce::SystemStats::getEnvironmentVariable("LATENT_VAE_DIR", {});
        env.isNotEmpty())
        dirs.add(juce::File(env));

    // 3. A "models" folder next to the executable / app bundle.
    const auto exeDir = juce::File::getSpecialLocation(
        juce::File::currentExecutableFile).getParentDirectory();
    dirs.add(exeDir.getChildFile("models"));

    // 4. Per-user documents location.
    dirs.add(juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                 .getChildFile("LatentPerturbations").getChildFile("models"));

    for (const auto& dir : dirs)
    {
        const auto enc = dir.getChildFile("encoder.pt");
        const auto dec = dir.getChildFile("decoder.pt");
        if (enc.existsAsFile() && dec.existsAsFile())
        {
            if (engine_.loadModel(enc, dec, errorMessage))
            {
                if (auto* settings = appProperties_.getUserSettings())
                    settings->setValue("modelDir", dir.getFullPathName());
                return true;
            }
            return false;
        }
    }

    errorMessage = "Could not find encoder.pt / decoder.pt. Click \"Load Model…\" "
                   "to choose the folder containing them.";
    return false;
}

bool LatentPerturbationsAudioProcessor::loadModelFromDir(const juce::File& dir,
                                                         juce::String& errorMessage)
{
    const auto enc = dir.getChildFile("encoder.pt");
    const auto dec = dir.getChildFile("decoder.pt");

    if (! (enc.existsAsFile() && dec.existsAsFile()))
    {
        errorMessage = "encoder.pt / decoder.pt not found in "
                     + dir.getFullPathName();
        return false;
    }

    if (! engine_.loadModel(enc, dec, errorMessage))
        return false;

    if (auto* settings = appProperties_.getUserSettings())
        settings->setValue("modelDir", dir.getFullPathName());

    return true;
}

//==============================================================================
void LatentPerturbationsAudioProcessor::prepareToPlay(double, int) {}
void LatentPerturbationsAudioProcessor::releaseResources() {}

bool LatentPerturbationsAudioProcessor::isBusesLayoutSupported(
    const BusesLayout& layouts) const
{
    const auto mono   = juce::AudioChannelSet::mono();
    const auto stereo = juce::AudioChannelSet::stereo();
    const auto in     = layouts.getMainInputChannelSet();
    const auto out    = layouts.getMainOutputChannelSet();

    return (out == mono || out == stereo) && (in == out || in.isDisabled());
}

void LatentPerturbationsAudioProcessor::processBlock(juce::AudioBuffer<float>&,
                                                     juce::MidiBuffer&)
{
    // Audio passthrough: the buffer is left untouched.
}

//==============================================================================
void LatentPerturbationsAudioProcessor::getStateInformation(juce::MemoryBlock& destData)
{
    const auto state = apvts.copyState();
    if (const auto xml = state.createXml())
        copyXmlToBinary(*xml, destData);
}

void LatentPerturbationsAudioProcessor::setStateInformation(const void* data,
                                                            int sizeInBytes)
{
    if (const auto xml = getXmlFromBinary(data, sizeInBytes))
        if (xml->hasTagName(apvts.state.getType()))
        {
            apvts.replaceState(juce::ValueTree::fromXml(*xml));
            syncEngineParameters();
        }
}

//==============================================================================
juce::AudioProcessorEditor* LatentPerturbationsAudioProcessor::createEditor()
{
    return new LatentPerturbationsAudioProcessorEditor(*this);
}

//==============================================================================
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new LatentPerturbationsAudioProcessor();
}
