#pragma once
#include "VaeModel.h"
#include <vector>

//==============================================================================
/**
 * @brief Available ways of combining the media latent with the webcam latent.
 *
 * The integer values map directly onto AudioParameterChoice indices, so their
 * order must remain stable across versions.
 */
enum class PerturbMode
{
    Additive,    ///< out = media + strength * webcam
    Lerp,        ///< out = (1 - strength) * media + strength * webcam
    ElementWise  ///< out = media * (1 + strength * (webcam - mean(webcam)))
};

//==============================================================================
/**
 * @brief Reseedable, non-learned random transform applied to the webcam latent.
 *
 * Before the webcam latent is mixed into the media latent it is passed through
 * a deterministic, pseudo-random transform so the perturbation has a distinct
 * character that changes whenever the user reseeds.  The transform combines:
 *   - a random per-channel scale and offset,
 *   - a random channel permutation,
 *   - a random spatial roll (wrap-around shift) per channel.
 *
 * The mapping is fully determined by an integer seed and the latent geometry,
 * so the same seed always produces the same transform.
 */
class RandomMapping
{
public:
    RandomMapping() = default;

    /**
     * @brief (Re)generate the random transform for a given latent geometry.
     *
     * Cheap to call; regenerated automatically when the seed or geometry
     * changes.  Safe to call every frame.
     *
     * @param seed     Integer seed; identical seeds yield identical transforms.
     * @param channels Number of latent channels.
     * @param height   Latent height.
     * @param width    Latent width.
     */
    void regenerate(int seed, int channels, int height, int width);

    /**
     * @brief Apply the current transform to a webcam latent.
     * @param webcam Latent to transform (geometry must match regenerate()).
     * @return Transformed latent of identical geometry.
     */
    Latent apply(const Latent& webcam) const;

private:
    int seed_     { std::numeric_limits<int>::min() };
    int channels_ { 0 };
    int height_   { 0 };
    int width_    { 0 };

    std::vector<float> scale_;        ///< Per-channel multiplicative factor.
    std::vector<float> offset_;       ///< Per-channel additive offset.
    std::vector<int>   permutation_;  ///< Channel permutation (size = channels).
    std::vector<int>   rollY_;        ///< Per-channel vertical roll amount.
    std::vector<int>   rollX_;        ///< Per-channel horizontal roll amount.
};

//==============================================================================
/**
 * @brief Combine a media latent with a (transformed) webcam latent.
 *
 * @param media    Latent encoded from the loaded image.
 * @param webcam   Latent encoded from the webcam (already passed through the
 *                 RandomMapping).
 * @param mode     Combination mode.
 * @param strength Blend amount in [0, 1] (interpretation depends on @p mode).
 * @return Perturbed latent, ready to be decoded.  If the geometries do not
 *         match, a copy of @p media is returned unchanged.
 */
Latent combineLatents(const Latent& media,
                      const Latent& webcam,
                      PerturbMode mode,
                      float strength);
