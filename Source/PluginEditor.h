#pragma once
#include <JuceHeader.h>
#include "PluginProcessor.h"

//==============================================================================
/**
 * @brief Dark visual theme for the Latent Perturbations UI.
 */
class LatentLookAndFeel : public juce::LookAndFeel_V4
{
public:
    LatentLookAndFeel();
};

//==============================================================================
/**
 * @brief Component that displays the latest decoded output image, scaled to fit.
 */
class ImageView : public juce::Component
{
public:
    /** @brief Replace the displayed image and repaint. */
    void setImage(const juce::Image& image);
    void paint(juce::Graphics& g) override;

private:
    juce::Image image_;
};

//==============================================================================
/**
 * @brief Editor (GUI) for the Latent Perturbations plugin.
 *
 * Hosts the live output display plus all user controls: load image, webcam
 * on/off and device selection, perturbation mode, strength, working
 * resolution, a reseed button for the random latent mapping, and an FPS /
 * status readout.  Webcam frames are captured via juce::CameraDevice and fed to
 * the processor's VideoEngine; the decoded result is polled on a timer.
 */
class LatentPerturbationsAudioProcessorEditor
    : public juce::AudioProcessorEditor,
      private juce::Timer,
      private juce::CameraDevice::Listener
{
public:
    explicit LatentPerturbationsAudioProcessorEditor(
        LatentPerturbationsAudioProcessor& p);
    ~LatentPerturbationsAudioProcessorEditor() override;

    void paint(juce::Graphics&) override;
    void resized() override;

private:
    //==========================================================================
    void timerCallback() override;

    /** @brief CameraDevice callback delivering a captured webcam frame. */
    void imageReceived(const juce::Image& image) override;

    /** @brief Open an image file and set it as the perturbation source. */
    void loadImage();

    /** @brief Prompt for a folder containing encoder.pt / decoder.pt and load it. */
    void loadModel();

    /** @brief Update the status label to reflect the current model state. */
    void updateModelStatus(const juce::String& fallbackMessage = {});

    /** @brief Assign a new random seed to the latent mapping. */
    void reseed();

    /** @brief Refresh the list of available camera devices. */
    void refreshCameraList();

    /** @brief Open/close the webcam according to current toggle + selection. */
    void updateCamera();

    LatentPerturbationsAudioProcessor& audioProcessor;
    LatentLookAndFeel laf_;

    //==========================================================================
    ImageView display_;

    juce::TextButton   loadButton_      { "Load Image" };
    juce::TextButton   loadModelButton_ { "Load Model" };
    juce::TextButton   reseedButton_    { "Reseed" };
    juce::ToggleButton webcamButton_    { "Webcam" };

    juce::ComboBox modeBox_, resolutionBox_, cameraBox_;
    juce::Slider   strengthSlider_;

    juce::Label modeLabel_, resolutionLabel_, cameraLabel_, strengthLabel_;
    juce::Label statusLabel_;   ///< Model / device status.
    juce::Label fpsLabel_;      ///< Live FPS readout.

    //==========================================================================
    using SliderAtt = juce::AudioProcessorValueTreeState::SliderAttachment;
    using ComboAtt  = juce::AudioProcessorValueTreeState::ComboBoxAttachment;
    using ButtonAtt = juce::AudioProcessorValueTreeState::ButtonAttachment;

    std::unique_ptr<ComboAtt>  modeAtt_, resolutionAtt_;
    std::unique_ptr<SliderAtt> strengthAtt_;
    std::unique_ptr<ButtonAtt> webcamAtt_;

    //==========================================================================
    std::unique_ptr<juce::CameraDevice> camera_;
    std::unique_ptr<juce::FileChooser>  chooser_;
    int openCameraIndex_ { -1 };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(
        LatentPerturbationsAudioProcessorEditor)
};
