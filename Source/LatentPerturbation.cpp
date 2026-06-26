#include "LatentPerturbation.h"
#include <random>
#include <numeric>
#include <algorithm>

//==============================================================================
void RandomMapping::regenerate(int seed, int channels, int height, int width)
{
    if (seed == seed_ && channels == channels_
        && height == height_ && width == width_)
        return;  // Already up to date.

    seed_     = seed;
    channels_ = channels;
    height_   = height;
    width_    = width;

    std::mt19937 rng(static_cast<std::uint32_t>(seed));
    std::uniform_real_distribution<float> scaleDist(0.5f, 1.5f);
    std::uniform_real_distribution<float> offsetDist(-0.5f, 0.5f);

    scale_.resize(static_cast<size_t>(channels));
    offset_.resize(static_cast<size_t>(channels));
    rollY_.resize(static_cast<size_t>(channels));
    rollX_.resize(static_cast<size_t>(channels));
    permutation_.resize(static_cast<size_t>(channels));

    std::iota(permutation_.begin(), permutation_.end(), 0);
    std::shuffle(permutation_.begin(), permutation_.end(), rng);

    for (int c = 0; c < channels; ++c)
    {
        scale_[(size_t) c]  = scaleDist(rng);
        offset_[(size_t) c] = offsetDist(rng);
        rollY_[(size_t) c]  = (height > 0)
            ? static_cast<int>(rng() % static_cast<std::uint32_t>(height)) : 0;
        rollX_[(size_t) c]  = (width > 0)
            ? static_cast<int>(rng() % static_cast<std::uint32_t>(width)) : 0;
    }
}

Latent RandomMapping::apply(const Latent& webcam) const
{
    if (! webcam.isValid()
        || webcam.channels != channels_
        || webcam.height   != height_
        || webcam.width    != width_)
        return webcam;  // Geometry mismatch: pass through untouched.

    Latent out;
    out.channels = channels_;
    out.height   = height_;
    out.width    = width_;
    out.data.resize(webcam.data.size());

    const int plane = height_ * width_;

    for (int c = 0; c < channels_; ++c)
    {
        const int   src    = permutation_[(size_t) c];   // Channel to read from.
        const float scale  = scale_[(size_t) c];
        const float offset = offset_[(size_t) c];
        const int   ry     = rollY_[(size_t) c];
        const int   rx     = rollX_[(size_t) c];

        const float* srcPlane = webcam.data.data() + src * plane;
        float*       dstPlane = out.data.data()    + c   * plane;

        for (int y = 0; y < height_; ++y)
        {
            const int sy = (y + ry) % height_;
            for (int x = 0; x < width_; ++x)
            {
                const int sx = (x + rx) % width_;
                const float v = srcPlane[sy * width_ + sx];
                dstPlane[y * width_ + x] = v * scale + offset;
            }
        }
    }

    return out;
}

//==============================================================================
Latent combineLatents(const Latent& media,
                      const Latent& webcam,
                      PerturbMode mode,
                      float strength)
{
    if (! media.isValid())
        return media;

    // Geometry mismatch (or no webcam yet): return the untouched media latent.
    if (! webcam.isValid()
        || webcam.channels != media.channels
        || webcam.height   != media.height
        || webcam.width    != media.width)
        return media;

    Latent out;
    out.channels = media.channels;
    out.height   = media.height;
    out.width    = media.width;
    out.data.resize(media.data.size());

    const size_t n = media.data.size();

    switch (mode)
    {
        case PerturbMode::Additive:
            for (size_t i = 0; i < n; ++i)
                out.data[i] = media.data[i] + strength * webcam.data[i];
            break;

        case PerturbMode::Lerp:
            for (size_t i = 0; i < n; ++i)
                out.data[i] = (1.0f - strength) * media.data[i]
                            + strength * webcam.data[i];
            break;

        case PerturbMode::ElementWise:
        {
            // Modulate the media latent by the zero-centred webcam latent so a
            // flat webcam image leaves the media untouched.
            float mean = 0.0f;
            for (size_t i = 0; i < n; ++i)
                mean += webcam.data[i];
            mean /= static_cast<float>(n);

            for (size_t i = 0; i < n; ++i)
                out.data[i] = media.data[i]
                            * (1.0f + strength * (webcam.data[i] - mean));
            break;
        }
    }

    return out;
}
