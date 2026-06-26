#include "PluginEditor.h"

//==============================================================================
namespace LatentTheme
{
    static const juce::Colour BG      { 0xff0d0d1a };
    static const juce::Colour HEADER  { 0xff16213e };
    static const juce::Colour PANEL   { 0xff1a1a2e };
    static const juce::Colour TRACK   { 0xff252550 };
    static const juce::Colour ACCENT  { 0xff4ad7d1 };
    static const juce::Colour PURPLE  { 0xff533483 };
    static const juce::Colour TEXT    { 0xffeaeaea };
    static const juce::Colour SUBTEXT { 0xff8888aa };
}

//==============================================================================
LatentLookAndFeel::LatentLookAndFeel()
{
    setColour(juce::ResizableWindow::backgroundColourId,    LatentTheme::BG);
    setColour(juce::Slider::backgroundColourId,             LatentTheme::TRACK);
    setColour(juce::Slider::thumbColourId,                  LatentTheme::ACCENT);
    setColour(juce::Slider::trackColourId,                  LatentTheme::PURPLE);
    setColour(juce::Slider::textBoxTextColourId,            LatentTheme::TEXT);
    setColour(juce::Slider::textBoxBackgroundColourId,      LatentTheme::PANEL);
    setColour(juce::Slider::textBoxOutlineColourId,         LatentTheme::PURPLE);
    setColour(juce::Label::textColourId,                    LatentTheme::TEXT);
    setColour(juce::ComboBox::backgroundColourId,           LatentTheme::PANEL);
    setColour(juce::ComboBox::textColourId,                 LatentTheme::TEXT);
    setColour(juce::ComboBox::outlineColourId,              LatentTheme::PURPLE);
    setColour(juce::ComboBox::arrowColourId,                LatentTheme::ACCENT);
    setColour(juce::PopupMenu::backgroundColourId,          LatentTheme::PANEL);
    setColour(juce::PopupMenu::textColourId,                LatentTheme::TEXT);
    setColour(juce::PopupMenu::highlightedBackgroundColourId, LatentTheme::PURPLE);
    setColour(juce::TextButton::buttonColourId,             LatentTheme::PURPLE);
    setColour(juce::TextButton::buttonOnColourId,           LatentTheme::ACCENT);
    setColour(juce::TextButton::textColourOffId,            LatentTheme::TEXT);
    setColour(juce::TextButton::textColourOnId,             juce::Colours::black);
    setColour(juce::ToggleButton::textColourId,            LatentTheme::TEXT);
    setColour(juce::ToggleButton::tickColourId,            LatentTheme::ACCENT);
}

//==============================================================================
void ImageView::setImage(const juce::Image& image)
{
    image_ = image;
    repaint();
}

void ImageView::paint(juce::Graphics& g)
{
    g.fillAll(juce::Colour(0xff05050a));
    g.setColour(LatentTheme::PURPLE);
    g.drawRect(getLocalBounds(), 1);

    if (image_.isValid())
    {
        g.drawImage(image_, getLocalBounds().reduced(1).toFloat(),
                    juce::RectanglePlacement::centred
                        | juce::RectanglePlacement::onlyReduceInSize);
    }
    else
    {
        g.setColour(LatentTheme::SUBTEXT);
        g.setFont(14.0f);
        g.drawText("Load an image to begin",
                   getLocalBounds(), juce::Justification::centred);
    }
}

//==============================================================================
namespace
{
    void setupLabel(juce::Label& l, const juce::String& text)
    {
        l.setText(text, juce::dontSendNotification);
        l.setFont(juce::Font(12.5f, juce::Font::plain));
        l.setColour(juce::Label::textColourId, LatentTheme::SUBTEXT);
        l.setJustificationType(juce::Justification::centredLeft);
    }
}

//==============================================================================
LatentPerturbationsAudioProcessorEditor::LatentPerturbationsAudioProcessorEditor(
    LatentPerturbationsAudioProcessor& p)
    : AudioProcessorEditor(&p), audioProcessor(p)
{
    setLookAndFeel(&laf_);

    addAndMakeVisible(display_);

    // --- Buttons ---
    loadButton_.onClick      = [this] { loadImage(); };
    loadModelButton_.onClick = [this] { loadModel(); };
    reseedButton_.onClick    = [this] { reseed(); };
    addAndMakeVisible(loadButton_);
    addAndMakeVisible(loadModelButton_);
    addAndMakeVisible(reseedButton_);
    addAndMakeVisible(webcamButton_);

    // --- Mode ---
    modeBox_.addItemList({ "Additive", "Lerp", "Element-wise" }, 1);
    addAndMakeVisible(modeBox_);
    setupLabel(modeLabel_, "Mode");
    addAndMakeVisible(modeLabel_);

    // --- Resolution (labels match the processor's resolution choices) ---
    resolutionBox_.addItemList(
        { "128 x 128", "256 x 256", "384 x 384", "512 x 512", "768 x 768" }, 1);
    addAndMakeVisible(resolutionBox_);
    setupLabel(resolutionLabel_, "Resolution");
    addAndMakeVisible(resolutionLabel_);

    // --- Strength ---
    strengthSlider_.setSliderStyle(juce::Slider::LinearHorizontal);
    strengthSlider_.setTextBoxStyle(juce::Slider::TextBoxRight, false, 60, 20);
    addAndMakeVisible(strengthSlider_);
    setupLabel(strengthLabel_, "Strength");
    addAndMakeVisible(strengthLabel_);

    // --- Camera selector ---
    addAndMakeVisible(cameraBox_);
    setupLabel(cameraLabel_, "Camera");
    addAndMakeVisible(cameraLabel_);
    refreshCameraList();
    cameraBox_.onChange      = [this] { updateCamera(); };
    webcamButton_.onClick    = [this] { updateCamera(); };

    // --- Status / FPS ---
    statusLabel_.setFont(juce::Font(juce::Font::getDefaultMonospacedFontName(),
                                    12.0f, juce::Font::plain));
    statusLabel_.setColour(juce::Label::textColourId, LatentTheme::SUBTEXT);
    addAndMakeVisible(statusLabel_);

    fpsLabel_.setFont(juce::Font(juce::Font::getDefaultMonospacedFontName(),
                                 12.0f, juce::Font::plain));
    fpsLabel_.setColour(juce::Label::textColourId, LatentTheme::ACCENT);
    fpsLabel_.setJustificationType(juce::Justification::centredRight);
    addAndMakeVisible(fpsLabel_);

    // --- APVTS attachments ---
    auto& v = audioProcessor.apvts;
    modeAtt_       = std::make_unique<ComboAtt> (v, "mode",       modeBox_);
    resolutionAtt_ = std::make_unique<ComboAtt> (v, "resolution", resolutionBox_);
    strengthAtt_   = std::make_unique<SliderAtt>(v, "strength",   strengthSlider_);
    webcamAtt_     = std::make_unique<ButtonAtt>(v, "webcam",     webcamButton_);

    // --- Try to load the VAE model from a default location ---
    juce::String err;
    if (! audioProcessor.loadDefaultModel(err))
        statusLabel_.setText("Model: " + err, juce::dontSendNotification);
    else
        updateModelStatus();

    setSize(720, 620);
    setResizable(true, true);
    setResizeLimits(480, 420, 4000, 4000);

    startTimerHz(60);
    updateCamera();
}

LatentPerturbationsAudioProcessorEditor::~LatentPerturbationsAudioProcessorEditor()
{
    stopTimer();
    if (camera_ != nullptr)
        camera_->removeListener(this);
    camera_.reset();
    setLookAndFeel(nullptr);
}

//==============================================================================
void LatentPerturbationsAudioProcessorEditor::paint(juce::Graphics& g)
{
    g.fillAll(LatentTheme::BG);

    const int headerH = 56;
    g.setColour(LatentTheme::HEADER);
    g.fillRect(0, 0, getWidth(), headerH);
    g.setColour(LatentTheme::ACCENT);
    g.fillRect(0, headerH - 2, getWidth(), 2);

    g.setColour(juce::Colours::white);
    g.setFont(juce::Font(22.0f, juce::Font::bold));
    g.drawText("Latent Perturbations", 16, 6, 400, 26,
               juce::Justification::centredLeft, false);

    g.setColour(LatentTheme::SUBTEXT);
    g.setFont(juce::Font(10.5f, juce::Font::italic));
    g.drawText("Real-time VAE latent-space webcam perturbation",
               16, 32, 460, 16, juce::Justification::centredLeft, false);
}

void LatentPerturbationsAudioProcessorEditor::resized()
{
    auto area = getLocalBounds();
    area.removeFromTop(56);                 // Header.

    auto bottom = area.removeFromBottom(28); // Status bar.
    statusLabel_.setBounds(bottom.removeFromLeft(bottom.getWidth() / 2).reduced(8, 4));
    fpsLabel_.setBounds(bottom.reduced(8, 4));

    auto controls = area.removeFromBottom(150).reduced(12, 8);

    auto row1 = controls.removeFromTop(28);
    loadButton_.setBounds(row1.removeFromLeft(110));
    row1.removeFromLeft(8);
    loadModelButton_.setBounds(row1.removeFromLeft(110));
    row1.removeFromLeft(8);
    reseedButton_.setBounds(row1.removeFromLeft(90));
    row1.removeFromLeft(8);
    webcamButton_.setBounds(row1.removeFromLeft(90));
    controls.removeFromTop(10);

    const int labelW = 84;
    auto placeRow = [&](juce::Label& lbl, juce::Component& c)
    {
        auto r = controls.removeFromTop(28);
        lbl.setBounds(r.removeFromLeft(labelW));
        c.setBounds(r);
        controls.removeFromTop(6);
    };

    placeRow(modeLabel_,       modeBox_);
    placeRow(resolutionLabel_, resolutionBox_);
    placeRow(strengthLabel_,   strengthSlider_);
    placeRow(cameraLabel_,     cameraBox_);

    display_.setBounds(area.reduced(12, 8));
}

//==============================================================================
void LatentPerturbationsAudioProcessorEditor::timerCallback()
{
    // Keep the engine in sync with any parameter changes (UI or host automation).
    audioProcessor.syncEngineParameters();

    auto& engine = audioProcessor.getEngine();
    display_.setImage(engine.getOutputImage());

    if (engine.isModelLoaded())
        updateModelStatus();

    fpsLabel_.setText(juce::String(engine.getFps(), 1) + " FPS",
                      juce::dontSendNotification);
}

void LatentPerturbationsAudioProcessorEditor::updateModelStatus(
    const juce::String& fallbackMessage)
{
    auto& engine = audioProcessor.getEngine();
    if (engine.isModelLoaded())
        statusLabel_.setText("Model OK  |  Device: " + engine.getDeviceName(),
                             juce::dontSendNotification);
    else if (fallbackMessage.isNotEmpty())
        statusLabel_.setText("Model: " + fallbackMessage,
                             juce::dontSendNotification);
}

//==============================================================================
void LatentPerturbationsAudioProcessorEditor::imageReceived(const juce::Image& image)
{
    audioProcessor.getEngine().pushWebcamFrame(image);
}

//==============================================================================
void LatentPerturbationsAudioProcessorEditor::loadImage()
{
    chooser_ = std::make_unique<juce::FileChooser>(
        "Select an image", juce::File{}, "*.png;*.jpg;*.jpeg;*.bmp;*.gif");

    const auto flags = juce::FileBrowserComponent::openMode
                     | juce::FileBrowserComponent::canSelectFiles;

    chooser_->launchAsync(flags, [this](const juce::FileChooser& fc)
    {
        const auto file = fc.getResult();
        if (file == juce::File{})
            return;

        const auto img = juce::ImageFileFormat::loadFrom(file);
        if (img.isValid())
            audioProcessor.getEngine().setSourceImage(img);
    });
}

void LatentPerturbationsAudioProcessorEditor::loadModel()
{
    chooser_ = std::make_unique<juce::FileChooser>(
        "Select the folder containing encoder.pt and decoder.pt", juce::File{});

    const auto flags = juce::FileBrowserComponent::openMode
                     | juce::FileBrowserComponent::canSelectDirectories;

    chooser_->launchAsync(flags, [this](const juce::FileChooser& fc)
    {
        const auto dir = fc.getResult();
        if (dir == juce::File{})
            return;

        juce::String err;
        audioProcessor.loadModelFromDir(dir, err);
        updateModelStatus(err);
    });
}

void LatentPerturbationsAudioProcessorEditor::reseed()
{
    if (auto* param = audioProcessor.apvts.getParameter("seed"))
    {
        const int newSeed = juce::Random::getSystemRandom().nextInt(100000);
        param->setValueNotifyingHost(
            param->getNormalisableRange().convertTo0to1(
                static_cast<float>(newSeed)));
    }
}

//==============================================================================
void LatentPerturbationsAudioProcessorEditor::refreshCameraList()
{
    cameraBox_.clear(juce::dontSendNotification);
    const auto devices = juce::CameraDevice::getAvailableDevices();
    for (int i = 0; i < devices.size(); ++i)
        cameraBox_.addItem(devices[i], i + 1);

    if (devices.size() > 0)
        cameraBox_.setSelectedId(1, juce::dontSendNotification);
}

void LatentPerturbationsAudioProcessorEditor::updateCamera()
{
    const bool wantCamera = webcamButton_.getToggleState();
    const int  index      = cameraBox_.getSelectedId() - 1;

    // Close the current camera if it should be off or the selection changed.
    if (camera_ != nullptr && (! wantCamera || index != openCameraIndex_))
    {
        camera_->removeListener(this);
        camera_.reset();
        openCameraIndex_ = -1;
    }

    if (wantCamera && camera_ == nullptr && index >= 0)
    {
        camera_.reset(juce::CameraDevice::openDevice(index));
        if (camera_ != nullptr)
        {
            camera_->addListener(this);
            openCameraIndex_ = index;
        }
        else
        {
            statusLabel_.setText("Could not open camera.",
                                 juce::dontSendNotification);
        }
    }
}
