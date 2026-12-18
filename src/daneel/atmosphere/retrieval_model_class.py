import numpy as np

# import matplotlib
# matplotlib.use('Agg')
import matplotlib.pyplot as plt

import taurex.log
# import contextlib
# import io
from pathlib import Path

from taurex.temperature import Isothermal
from taurex.temperature import Guillot2010
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.model import TransmissionModel
from taurex.contributions import AbsorptionContribution
from taurex.optimizer import NestleOptimizer
from taurex.cache import OpacityCache, CIACache
# from taurex.spectrum import ArraySpectrum
from taurex.data.spectrum.observed import ObservedSpectrum
# from taurex.binning import SimpleBinner
from taurex.pressure import SimplePressureProfile


class AtmosphereRetrieval: 
    def __init__(self, p_dictionary:dict):
        self.xsecs_path = p_dictionary.get('dataset_path')

        self.planet_name = p_dictionary.get('planet_name')
        self.planet_radius = p_dictionary.get('planet_radius')
        self.planet_mass = p_dictionary.get('planet_mass')
        self.star_radius = p_dictionary.get('star_radius')
        self.star_temperature = p_dictionary.get('star_temperature')
        self.temp = p_dictionary.get ('temp')

        self.fill_gases= p_dictionary.get ('fill_gases', ['H2','He'])
        self.fill_ratio= p_dictionary.get ('fill_ratio', 0.172)
        self.gases= p_dictionary.get ('gases')
        self.abundances= p_dictionary.get ('abundances')
        if not len(self.gases) == len(self.abundances):
            raise ValueError('Gases and abundances keys in the yaml file must have the same size!')

        self.nlayers= p_dictionary.get ('nlayers', 30)
        self.temperature_profile = p_dictionary.get('temperature_profile', 'Isothermal')
        self.live_points = p_dictionary.get('num_live_points', 15)
        self.tol = p_dictionary.get('tol', 1.)
        self.output_dir = p_dictionary.get('output_dir', 'outputs/retrieval_model')
        self.fit_params = p_dictionary.get('fit_parameters', {}) 
        self.atm_min_pressure = p_dictionary.get('atm_min_pressure', 1e-3)
        self.atm_max_pressure = p_dictionary.get('atm_max_pressure', 1e6)

        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        spectrum_path = p_dictionary.get('spectrum_path')
        self.obs = ObservedSpectrum(spectrum_path)


    def load_xsecs(self):
        OpacityCache().clear_cache()
        CIACache().set_cia_path(f"{self.xsecs_path}/cia/hitran")
        OpacityCache().set_opacity_path(f"{self.xsecs_path}/xsecs")


    def build_tm(self):
        self.temperature_profile = self.temperature_profile.lower()
        if self.temperature_profile == 'isothermal':
            temp_profile = Isothermal(T=self.temp)
        elif (self.temperature_profile == 'guillot') | (self.temperature_profile == 'guillot2010'):
            temp_profile = Guillot2010(T_irr=self.temp)
        else:
            raise ValueError('Invalid temperature profile, look at README for supported profiles.')
        # iso_temp = Isothermal(T=self.temp)

        # temp_profile = iso_temp
        planet = Planet(planet_radius=self.planet_radius, planet_mass=self.planet_mass)
        star = BlackbodyStar(temperature=self.star_temperature, radius=self.star_radius)

        chemistry = TaurexChemistry(fill_gases=self.fill_gases, ratio=self.fill_ratio)
        if self.gases and self.abundances:
            for molecule, mix_ratio in zip(self.gases, self.abundances): 
                chemistry.addGas(ConstantGas(molecule_name=molecule, mix_ratio=mix_ratio))
        # elif self.gases:
        #     for molecule in self.gases:
        #         chemistry.addGas(ConstantGas(molecule_name=molecule, mix_ratio=1e-4))
        press_profile = SimplePressureProfile(
            nlayers=self.nlayers,
            atm_min_pressure=self.atm_min_pressure,
            atm_max_pressure=self.atm_max_pressure,
        )
        self.tm = TransmissionModel(
            planet=planet, 
            star=star,
            temperature_profile=temp_profile, 
            chemistry=chemistry,
            pressure_profile=press_profile
            # atm_min_pressure=self.atm_min_pressure,
            # atm_max_pressure=self.atm_max_pressure,
            # nlayers=self.nlayers 
        )
        self.tm.add_contribution(AbsorptionContribution()) 
        self.tm.build()

        # pressure_prof = getattr(self.tm, "pressureProfile", None)
        # temp_prof = getattr(self.tm, "temperatureProfile", None)

        press_profile.compute_pressure_profile()

        chemistry.initialize_chemistry(
            nlayers=self.nlayers,
            temperature_profile=temp_profile,
            pressure_profile=press_profile.profile,
        )
        
        temp_profile.initialize_profile(
            planet=planet, 
            nlayers=self.nlayers, 
            pressure_profile=press_profile.profile,
            )
        # temp_profile.planet = planet
        
        
        # print('Available fitting parameters:')
        # for name in sorted(self.tm.fittingParameters.keys()):
        #     print(f'  {name}')


    def optimization(self):
        # wngrid = np.sort(10000/np.linspace(1,5,50))
        # bn = SimpleBinner(wngrid=wngrid)

        # bin_obs= bn.bindown(self.obs.wavenumberGrid, self.obs.spectrum)
        # errorbars = bn.bindown(self.obs.wavenumberGrid, self.obs.errorBar)

        self.obin = self.obs.create_binner()
        self.opt = NestleOptimizer(num_live_points=self.live_points)
        self.opt.set_model(self.tm)
        self.opt.set_observed(self.obs)

        for param_name, settings in self.fit_params.items(): 
            if param_name in ("T", "T_irr"):
                if self.temperature_profile == "isothermal":
                    param_name = "T"
                elif self.temperature_profile in ("guillot", "guillot2010"):
                    param_name = "T_irr"
            self.opt.enable_fit(param_name)
            if 'bounds' in settings:
                self.opt.set_boundary(param_name, settings['bounds'])
        
        print('Fitting parameters:')
        for param in self.opt.fitting_parameters:
            print(f'  {param.fit_name}: bounds = {param.boundaries}')

        taurex.log.disableLogging()
        # with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        self.solution = self.opt.fit()
        print("Fit completed")


    def plot(self, output_path: str | None = None):
        for solution, optimized_map, optimized_value, values in self.opt.get_solution():
            self.opt.update_model(optimized_map)
            # plt.figure()
            # plt.errorbar(self.obs.wavelengthGrid, self.obs.spectrum, self.obs.errorBar, label='Obs')
            # plt.plot(self.obs.wavelengthGrid, self.obin.bin_model(self.tm.model(self.obs.wavenumberGrid))[1], label='TM')
            # plt.legend()
            # plt.show()
        fit_info = values[1][1]
        log_gases = {f'log_{g}' for g in self.gases}
        print("Best-fit values:")
        for name, value in zip(self.opt.fit_names, optimized_value):
            sm = fit_info[name]["sigma_m"]
            sp = fit_info[name]["sigma_p"]
            if name in log_gases:
                linear_val = 10.0**value
                lin_m = linear_val - 10.0 ** (value - sm)
                lin_p = 10.0 ** (value + sp) - linear_val
                print(
                    f"{name[4:]} = {linear_val:.4e} (-{lin_m:.2e} / +{lin_p:.2e}) \n  [log10: {value:.4f} (-{sm:.4f} / +{sp:.4f})]"
                )
            else:
                print(f"{name} = {value:.4f} (-{sm:.2e} / +{sp:.2e})")

        output_name = 'retrieved_spectrum.dat'
        output_file = self.output_dir / output_name
        data_to_save = np.column_stack([self.obs.wavelengthGrid, self.obs.spectrum, self.obs.errorBar, self.obin.bin_model(self.tm.model(self.obs.wavenumberGrid))[1]])
        np.savetxt(
            output_file, 
            data_to_save, 
            header="WAVELNG TRANDEP_SOURCE TRANDEPERR_SOURCE TRANDEP_MODEL_BINNED "
        )

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        ax1.errorbar(
            self.obs.wavelengthGrid,
            self.obs.spectrum,
            yerr=self.obs.errorBar,
            fmt=".",
            markersize=3,
            elinewidth=0.8,
            capsize=1.5,
            alpha=0.8,
            label="Original spectrum",
        )
        ax1.plot(self.obs.wavelengthGrid, self.obin.bin_model(self.tm.model(self.obs.wavenumberGrid))[1], lw=1.8, label="Best fit")
        ax1.set_xscale("log")
        ax1.set_ylabel(r"Transit depth [$(R_p/R_{star})^2$]")
        ax1.set_title(f'{self.planet_name} - Spectrum and best fit')
        ax1.grid(True, which="both", alpha=0.2)
        ax1.legend(loc="upper left")

        residual = self.obs.spectrum - self.obin.bin_model(self.tm.model(self.obs.wavenumberGrid))[1]

        ax2.axhline(0.0, color="black", lw=1, ls="--", alpha=0.7)
        ax2.errorbar(
            self.obs.wavelengthGrid,
            residual,
            yerr=self.obs.errorBar,
            fmt=".",
            markersize=3,
            elinewidth=0.8,
            capsize=1.5,
            alpha=0.8,
            color="tab:red",
        )
        ax2.set_xscale("log")
        ax2.set_xlabel(r"Wavelength [$\mu$m]")
        ax2.set_ylabel("Residuals")
        ax2.grid(True, which="both", alpha=0.2)

        plt.tight_layout()
        name = output_path or "spectrum_retrieve.png"
        out_file = self.output_dir / name
        plt.savefig(out_file)
        plt.close()


    def run(self):
        self.load_xsecs()
        self.build_tm()
        # self.loading_data()
        self.optimization()