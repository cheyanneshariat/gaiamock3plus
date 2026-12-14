"""Compare mass and Gaia G light for the components of an identified orbit."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from gaiamock3plus.gaiamock_tertiary import _main_sequence_table


_SOLAR_GM = 1.3271244e20  # Nominal solar mass parameter in m^3/s^2.
_AU_M = 149597870700.

# Uncertainty of the DR4 parallax bias used by the DPAC BH paper (225, p. 2, draft):
# 2 µas random and about 5 µas systematic (Lindegren et al. 2026), applied as 7 µas.
DR4_PARALLAX_BIAS_SIGMA_MAS = 0.007


def corrected_parallax(parallax_mas, parallax_error_mas, tentative_parallax_bias_mas,
                       bias_error_mas=DR4_PARALLAX_BIAS_SIGMA_MAS):
    """Correct an orbit (or any NSS or AGIS) parallax for the DR4 zero point.

    DR4 recommends the single-star zero point for unresolved binaries
    (Arenou et al. 2026, Sect. 3.4.1, draft) from gaia_source's
    tentative_parallax_bias. Corrected = parallax - bias, as for the DR3
    zero point; the bias is usually negative. Check: Cygnus X-1 goes from
    0.4575 to 0.507 mas (DPAC 225, Sect. 4.2, draft). Apply it once, to the
    parallax used in a0 / parallax, and never to an already corrected value.
    Returns (corrected parallax, its error with the bias error in quadrature).
    """
    plx, err, bias, bias_err = (np.asarray(v, float) for v in (
        parallax_mas, parallax_error_mas, tentative_parallax_bias_mas, bias_error_mas))
    if not (np.all(np.isfinite(plx)) and np.all(np.isfinite(bias)) and np.all(err >= 0) and np.all(bias_err >= 0)):
        raise ValueError("give finite parallaxes and biases and nonnegative errors")
    return plx - bias, np.hypot(err, bias_err)


@dataclass(frozen=True, kw_only=True)
class CompanionEvidence:
    """Independent constraints for an ordered pair (reference, companion).

    All intervals are (lower, upper). Give period in days, companion mass
    in solar masses, reference light as absolute Gaia G magnitude, and
    companion light as a fraction of the total G light of the pair. The
    reference may be an unresolved luminous binary. Use its combined G.

    Use a reviewed dynamical mass and intervals broad enough to include
    uncertainties and systematics. Supply provenance for the mass and light.
    Set association_verified after independently verifying the identities.
    Only light_status='validated_independent' participates in an exclusion.
    Use light_kind='upper_limit' with g_light_fraction=(0, upper) for a
    nondetection. Light from the same fitted CCDs is conditional evidence.
    """

    source_id: str | int
    pair: tuple
    period_days: tuple
    companion_mass_msun: tuple | None = None
    reference_absolute_g_mag: tuple | None = None
    g_light_fraction: tuple | None = None
    association_verified: bool = False
    mass_provenance: str = ""
    light_provenance: str = ""
    light_kind: str = "measurement"
    light_status: str = "unvalidated"

    def __post_init__(self):
        if (self.source_id is None or not str(self.source_id).strip()
                or not isinstance(self.pair, (tuple, list)) or len(self.pair) != 2):
            raise ValueError("give a source ID and an ordered pair of component identifiers")
        labels = tuple(str(a).strip() if a is not None else "" for a in self.pair)
        if not all(labels) or labels[0] == labels[1]:
            raise ValueError("give distinct labels for the reference and companion")
        object.__setattr__(self, "pair", labels)
        for name in ("period_days", "companion_mass_msun", "reference_absolute_g_mag", "g_light_fraction"):
            value = getattr(self, name)
            if value is None and name != "period_days":
                continue
            x = np.asarray(value, dtype=float)
            if x.shape != (2,) or not np.isfinite(x).all() or x[1] < x[0]:
                raise ValueError(f"{name} must be a finite (lower, upper) interval")
            if name in ("period_days", "companion_mass_msun") and x[0] <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, tuple(float(v) for v in x))
        if self.light_kind not in ("measurement", "upper_limit"):
            raise ValueError("light_kind must be measurement or upper_limit")
        if self.light_status not in ("validated_independent", "unvalidated", "ccd_conditional"):
            raise ValueError("unrecognized light_status")
        if self.g_light_fraction is not None:
            lower, upper = self.g_light_fraction
            if lower < 0 or not 0 < upper <= 1 or (self.light_kind == "upper_limit" and lower != 0):
                raise ValueError("give a physical light interval, with lower endpoint zero for an upper limit")


def primary_rv_companion_mass(period_days, eccentricity, inclination_deg, k_kms, reference_mass_msun):
    """Solve the exact single-lined mass function in solar masses.

    K is the barycentric RV semiamplitude of the reference star or subsystem,
    in km/s. Its mass may be the sum of the stars in an inner binary. Use
    aligned draws of the inputs to retain the inferred correlations. This
    transformation supplies no uncertainty estimates or association on its own.
    """
    p, ecc, inc, k, mass = np.broadcast_arrays(*(np.asarray(v, float) for v in (
        period_days, eccentricity, inclination_deg, k_kms, reference_mass_msun)))
    if (any(not np.all(np.isfinite(x)) for x in (p, ecc, inc, k, mass))
            or np.any((p <= 0) | (ecc < 0) | (ecc >= 1) | (inc <= 0) | (inc >= 180)
                      | (k < 0) | (mass <= 0))):
        raise ValueError("give finite physical orbital and reference-mass draws")
    # Use the nominal solar mass parameter in m^3/s^2 and SI time and speed.
    x = (p * 86400 / (2*np.pi*_SOLAR_GM)
         * (k*1000 * np.sqrt(1-ecc**2) / np.sin(np.deg2rad(inc)))**3)
    if not np.isfinite(x).all() or np.any(x > np.finfo(float).max/8):
        raise ValueError("the mass function cannot be evaluated at the supplied precision")
    lo, hi = np.zeros_like(x), np.maximum(mass, 4*x)
    for _ in range(80):
        mid = lo + (hi-lo)/2
        predicted = mid * (1/(1+mass/mid))**2
        low = predicted < x
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    answer = np.where(x > 0, lo+(hi-lo)/2, 0.)
    return float(answer) if answer.ndim == 0 else answer


def outer_mass_light_solutions(period_days, eccentricity, inclination_deg, k_kms,
                               reference_mass_msun, parallax_mas, photocenter_a_mas):
    """Map aligned outer-orbit draws to two conditional Gaia G light fractions.

    The reference is the independently identified RV star or inner subsystem.
    Its RV semiamplitude K must describe the outer reflex motion. The Gaia
    photocenter must measure that same orbit with constant light fractions.
    Use a jointly constrained inclination, even when the reference is an SB2.

    The last axis of g_light_fraction gives B - a0/a_rel and B + a0/a_rel,
    where B is the companion mass fraction. These branches place the outer
    photocenter on the reference or companion side of the barycentre.
    physically_allowed marks fractions in [0, 1]. Incompatible fractions are
    retained. This transformation supplies no branch weights or uncertainty
    calibration. Its mass and light constraints come from the same orbit.
    """
    p, e, inc, k, reference, parallax, a0 = np.broadcast_arrays(*(np.asarray(value, float) for value in (
        period_days, eccentricity, inclination_deg, k_kms, reference_mass_msun,
        parallax_mas, photocenter_a_mas)))
    if (not np.all(np.isfinite(parallax)) or not np.all(np.isfinite(a0))
            or np.any((parallax <= 0) | (a0 < 0) | (k <= 0))):
        raise ValueError("give positive parallax and RV amplitude, and nonnegative photocenter axis")
    companion = primary_rv_companion_mass(p, e, inc, k, reference)
    total = reference + companion
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        relative = parallax * (np.cbrt(_SOLAR_GM) / _AU_M) * np.cbrt(total) * (p * 86400 / (2*np.pi))**(2/3)
        offset = a0 / relative
    if not np.all(np.isfinite(relative) & (relative > 0) & np.isfinite(offset)):
        raise ValueError("the relative orbit cannot be evaluated at the supplied precision")
    mass_fraction = companion / total
    light = np.stack((mass_fraction - offset, mass_fraction + offset), axis=-1)
    tolerance = 8 * np.finfo(float).eps
    physical = (light >= -tolerance) & (light <= 1 + tolerance)
    light = np.where(physical, np.clip(light, 0., 1.), light)
    return dict(companion_mass_msun=companion, relative_a_mas=relative, companion_mass_fraction=mass_fraction,
                g_light_fraction=light, physically_allowed=physical)


def _light_floor(mass_interval, brightest_reference_g, dimming, pair):
    masses, magnitudes = _main_sequence_table()
    low, high = mass_interval
    min_mass, max_mass = masses[[0, -1]]
    # Keep every allowed pair in the domain. A very extreme split may
    # otherwise need a brighter member beyond the range of the relation.
    if pair:
        if low < 2*min_mass or high > min_mass + max_mass:
            return None
    elif low < min_mass or high > max_mass:
        return None
    faint_magnitudes = np.maximum.accumulate(magnitudes[::-1])[::-1]

    def log_relative_flux(m):
        mag = np.interp(np.log(m), np.log(masses), faint_magnitudes)
        return -.4*np.log(10)*(mag + dimming - brightest_reference_g)

    if pair:
        # A lower bound on the pair flux in every split bin. The fainter
        # permitted flux at either endpoint protects against grid sampling
        # falsely rejecting the family. Consider every supported mass split.
        split = np.geomspace(min_mass, low/2, 513)
        log_ratio = np.min(np.logaddexp(log_relative_flux(split[:-1]), log_relative_flux(low-split[1:])))
    else:
        log_ratio = log_relative_flux(low)
    return float(expit(log_ratio))


def assess_companion(system, evidence, *, dwarf_dimming_mag=None):
    """Test two ordinary stellar hypotheses, conditional on supplied bounds.

    Supply an explicit nonnegative dimming allowance for the dwarf relation.
    This allowance must be justified for the known population. A separately
    validated light range or upper limit must be associated with the same
    companion as the mass. The result describes the tested ordinary models,
    without assigning a compact-object class or counting hidden components.
    """
    if not isinstance(evidence, CompanionEvidence):
        raise TypeError("evidence must be CompanionEvidence")
    if dwarf_dimming_mag is not None and (not np.isfinite(dwarf_dimming_mag) or dwarf_dimming_mag < 0):
        raise ValueError("dwarf_dimming_mag must be finite and nonnegative")
    direct_reason = (
        ("target_id_unverified", system.get("source_id") != str(evidence.source_id)),
        ("component_association_unverified", evidence.association_verified is not True),
        ("reference_component_mismatch",
         system.get("reference_component") not in (None, evidence.pair[0])),
        ("centroid_blend_unchecked", system.get("source_status") == "blend_unchecked"),
        ("additional_signal_unresolved", system.get("second_status") in ("unresolved", "search_unresolved")),
    )
    reasons = [name for name, hold in direct_reason if hold]
    periods = system["supported_periods_days"]
    lo, hi = evidence.period_days
    matched = [period for period in periods if lo <= period <= hi]
    if len(matched) != 1:
        reasons.append("no_unique_supported_period_for_the_pair")
    elif system["route"] in ("along_scan_rv", "along_scan_paired_rv"):
        index = periods.index(matched[0])
        assessment = system["period_assessments"][index]
        if system["route"] == "along_scan_paired_rv":
            support = {name: entry["status"] for name, entry in assessment["support_by_observable"].items()}
        else:
            support = {name: assessment[f"{name}_support"] for name in ("al", "rv")}
        if not all(support.get(name) == "candidate" for name in ("al", "rv")):
            reasons.append("shared_motion_not_supported_in_both_observables")
    if evidence.companion_mass_msun is None or not str(evidence.mass_provenance or "").strip():
        reasons.append("missing_dynamical_mass_evidence")
    if evidence.reference_absolute_g_mag is None:
        reasons.append("missing_reference_brightness")
    if evidence.g_light_fraction is None:
        reasons.append("missing_light_evidence")
    elif evidence.light_status != "validated_independent" or not str(evidence.light_provenance or "").strip():
        reasons.append("light_evidence_unvalidated_or_conditional")
    if dwarf_dimming_mag is None:
        reasons.append("dwarf_relation_allowance_unspecified")
    result = dict(status="withheld", reasons=tuple(reasons), models={}, pair=evidence.pair,
                  matched_period_days=matched[0] if len(matched) == 1 else None,
                  light_kind=evidence.light_kind, multiplicity_status="unconstrained_by_this_test")
    if reasons:
        return result
    upper = evidence.g_light_fraction[1]
    for family, pair in (("ordinary_single", False), ("ordinary_pair", True)):
        floor = _light_floor(evidence.companion_mass_msun, evidence.reference_absolute_g_mag[0],
                             dwarf_dimming_mag, pair)
        status = "outside_model_domain" if floor is None else "excluded" if upper < floor else "not_excluded"
        result["models"][family] = dict(status=status, g_fraction_lower_bound=floor)
    states = tuple(x["status"] for x in result["models"].values())
    if states == ("excluded", "excluded"):
        status = "both_ordinary_models_excluded"
    elif "outside_model_domain" in states:
        status = "incomplete_stellar_comparison"
    elif "excluded" in states:
        status = "one_ordinary_model_excluded"
    else:
        status = "ordinary_models_not_excluded"
    return dict(result, status=status, g_fraction_upper_bound=upper,
                dwarf_dimming_mag=dwarf_dimming_mag, evidence=evidence)
