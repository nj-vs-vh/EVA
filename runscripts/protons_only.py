import argparse

import numpy as np
from crams import InjectionLognormalDist, PropagationParams

from cr_knee_fit import experiments
from cr_knee_fit.analysis import FitConfig, PlotsConfig
from cr_knee_fit.cr_models.crams import SHARED_PROPAGATION, CramsModel, init_injection
from cr_knee_fit.cr_models.pheno import (
    LognormalSourceMaxAcceleration,
    LognormalSourceMaxAccelerationConfig,
    PhenomenologicalModel,
    PopulationMetadata,
    SharedPowerLawSpectrum,
)
from cr_knee_fit.cr_models.utils import Param
from cr_knee_fit.elements import Element
from cr_knee_fit.fit_data import (
    DataConfig,
    SpectrumDataConfig,
)
from cr_knee_fit.local import LocalRunOptions, get_analysis_name, run_local
from cr_knee_fit.model import CRModel, Model
from cr_knee_fit.plotting import PosteriorPlotConfig
from cr_knee_fit.shifts import ExperimentEnergyScaleShifts


def generate_pheno() -> list[CRModel]:

    le = PhenomenologicalModel(
        base_spectra=[
            SharedPowerLawSpectrum(
                lgI_per_element={
                    Element.H: -4.0,
                },
                alpha=2.66,
            )
        ],
        cutoff=LognormalSourceMaxAcceleration(
            lg_cut=4.3,
            sigma=0.4,
            beta=1,
            config=LognormalSourceMaxAccelerationConfig(),
        ),
        population_meta=PopulationMetadata(name="LE", linestyle="-"),
    )

    he = PhenomenologicalModel(
        base_spectra=[
            SharedPowerLawSpectrum(
                lgI_per_element={
                    Element.H: -5.4,
                },
                alpha=2.19,
            )
        ],
        cutoff=LognormalSourceMaxAcceleration(
            lg_cut=6.1,
            sigma=0.4,
            beta=1,
            config=LognormalSourceMaxAccelerationConfig(fixed_beta=1.0),
        ),
        population_meta=PopulationMetadata(name="HE", linestyle="--"),
    )

    return [le, he]


def generate_crams() -> list[CRModel]:
    crams_LE = CramsModel.make(
        to_high_E=True,
        randomize_init=True,
        init_propagation=PropagationParams(
            H_kpc=Param.frozen(7.0),
            D_0_cm2_sec=Param.fitted(3.21e28, 1e26),
            v_A_km_sec=Param.fitted(1.67, 0.1),
            R_b_GV=Param.fitted(10**2.61, 1),
            delta=Param.fitted(0.47, 0.01),
            ddelta=Param.fitted(0.332, 0.01),
            smoothness=Param.frozen(0.1),
            phi=Param.fitted(0.51, 0.05),
            X_src=Param.frozen(-1.0),
        ),
        init_injection=init_injection(
            fitted_abundances={
                Element.H: Param.fitted_relative(0.042, 0.01),
            },
            frozen_abundances={el: 0.0 for el in Element.regular()},
            slopes=[Param.fitted(4.45, 0.01)],
            features=[
                InjectionLognormalDist(
                    R_mean_GV=Param.fitted(10**4.48, 100),
                    sigma=Param.fitted(0.514, 0.01),
                    beta=Param.frozen(1.0),
                )
            ],
        ),
        population_meta=PopulationMetadata(name="LE", linestyle="--"),
    )

    crams_HE = CramsModel.make(
        to_high_E=True,
        randomize_init=True,
        init_propagation=SHARED_PROPAGATION,
        init_injection=init_injection(
            fitted_abundances={Element.H: Param.fitted_relative(0.000692, 0.01)},
            frozen_abundances={el: 0.0 for el in Element.regular()},
            slopes=[Param.fitted(4.1, 0.001)],
            features=[
                InjectionLognormalDist(
                    R_mean_GV=Param.fitted(10**6.4, 1000),
                    sigma=Param.fitted(0.4, 0.02),
                    beta=Param.frozen(1.0),
                )
            ],
        ),
        population_meta=PopulationMetadata(name="HE", linestyle=":"),
    )
    return [crams_LE, crams_HE]


def run(
    analysis_name: str,
    opts: LocalRunOptions,
    use_crams: bool,
):
    Rmin = 10 if use_crams else 400
    # set_default_chi2_method("dimidated")

    fit_data_config = DataConfig(
        spectra=[
            SpectrumDataConfig(experiments.ams02, spec=Element.H, bounds=((Rmin), np.inf)),
            SpectrumDataConfig(experiments.dampe, Element.H, bounds=((Rmin), np.inf)),
            SpectrumDataConfig(experiments.lhaaso_sibyll, Element.H),
        ],
    )

    validation_data_config = DataConfig().excluding(fit_data_config)

    def generate_guess() -> Model:
        return Model(
            populations=generate_crams() if use_crams else generate_pheno(),
            energy_shifts=ExperimentEnergyScaleShifts({}),
        )

    config = FitConfig.from_guessing_func(
        name=analysis_name,
        fit_data=fit_data_config,
        mcmc=None,
        generate_guess=generate_guess,
        plots=PlotsConfig(
            validation_data_config=validation_data_config,
            datasets=True,
            observables=True,
            corner=True,
            elements=PosteriorPlotConfig(
                ylim_override=(3e3, 5e4),
                xlim_override=(1e1, 5e7),
                population_contribs_best_fit=True,
            ),
            observables_posterior=PosteriorPlotConfig(
                max_margin_around_data=0.5,
                margin_around_fitted_data_only=True,
            ),
        ),
    )
    config.optimizer = "minuit"

    run_local(config=config, opts=opts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--use-crams",
        action="store_true",
        help="Use CRAMS model instead of phenomenological model",
    )

    opts = LocalRunOptions.parse(parser)
    analysis_name = get_analysis_name(__file__, opts)
    use_crams = opts.args_raw.use_crams
    analysis_name = f"{analysis_name}_{'crams' if use_crams else 'pheno'}"

    run(
        analysis_name=analysis_name,
        opts=opts,
        use_crams=use_crams,
    )
