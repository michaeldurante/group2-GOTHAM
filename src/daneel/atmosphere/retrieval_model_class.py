import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import taurex.log
from taurex.temperature import Isothermal
from taurex.temperature import Guillot2010
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.model import TransmissionModel
from taurex.contributions import AbsorptionContribution, CIAContribution, RayleighContribution, SimpleCloudsContribution
from taurex.optimizer import NestleOptimizer
from taurex.cache import OpacityCache, CIACache
from taurex.data.spectrum.observed import ObservedSpectrum
from taurex.pressure import SimplePressureProfile

import corner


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

        self.cia = p_dictionary.get('cia', False)
        self.rayleigh = p_dictionary.get('rayleigh', False)
        self.clouds = p_dictionary.get('clouds', False)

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

        # print(temp_profile)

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
        )
        self.tm.add_contribution(AbsorptionContribution())
        if self.clouds:
            self.tm.add_contribution(SimpleCloudsContribution(clouds_pressure=1e2))
        if self.cia:
            self.tm.add_contribution(CIAContribution(cia_pairs=['H2-H2', 'H2-He']))
        elif self.rayleigh:
            self.tm.add_contribution(RayleighContribution())
        else:
            pass
        self.tm.build()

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
        
        # print('Available fitting parameters:')
        # for name in sorted(self.tm.fittingParameters.keys()):
        #     print(f'  {name}')


    def optimization(self):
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
        self.solution = self.opt.fit()
        print("Fit completed")


    def plot(self, output_path: str | None = None):
        for solution, optimized_map, optimized_value, values in self.opt.get_solution():
            self.opt.update_model(optimized_map)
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
                
        ########## poi definisci le altre variabili qui per non portare fuori nomi giganti #########
        wl = self.obs.wavelengthGrid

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
        # ax1.set_xscale("log")
        ax1.set_ylabel(r"Transit depth [$(R_p/R_{star})^2$]")
        ax1.set_xlim(wl.min(), wl.max())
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
        # ax2.set_xscale("log")
        ax2.set_xlabel(r"Wavelength [$\mu$m]")
        ax2.set_ylabel("Residuals")
        ax2.grid(True, which="both", alpha=0.2)

        plt.tight_layout()
        name = output_path or "spectrum_retrieved.png"
        out_file = self.output_dir / name
        plt.savefig(out_file)
        plt.close()


    def plot_corner(self, output_path: str = "corner_plot.png"):
        nestle_res = self.opt._nestle_output["solution"]
        samples = nestle_res["samples"] if "samples" in nestle_res else nestle_res["tracedata"]
        weights = nestle_res["weights"]

        gas_abund = dict(zip(self.gases, self.abundances))
        truths = []
        labels = []
        for name in self.opt.fit_names:
            if name == "planet_radius":
                labels.append(r"$R_p$ [$R_J$]")
                truths.append(self.planet_radius)
            elif name in ('T', 'T_irr'):
                truths.append(self.temp)
                if name == "T_irr":
                    labels.append(r"$T_{\mathrm{irr}}$ [K]")
                elif name == "T":
                    labels.append(r"$T$ [K]")
            elif name.startswith("log_"):
                labels.append(rf"$\log_{{10}}(\mathrm{{{name[4:]}}})$")
                mol = name[4:]
                val = gas_abund.get(mol)
                truths.append(np.log10(val) if val is not None else None)
            else:
                labels.append(name)
                truths.append(None)

        fig = corner.corner(
            samples,
            weights=weights,
            labels=labels,
            truths=truths,
            truth_color="tab:orange",
            range=[0.999] * samples.shape[1],
            quantiles=[0.16, 0.5, 0.84],
            show_titles=True,
            title_fmt=".3f",
            title_kwargs={"fontsize": 10},
            bins=25,
            smooth=1.0,
            color="tab:blue",
            fill_contours=True,
            levels=(0.68, 0.95),
        )

        out_file = Path(self.output_dir) / output_path
        fig.savefig(out_file, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Corner plot saved to {out_file}")

        np.savez(
            Path(self.output_dir) / "posteriors.npz",
            samples=samples,
            weights=weights,
            names=np.array(self.opt.fit_names),
        )


    def run(self):
        self.load_xsecs()
        self.build_tm()
        self.optimization()
        self.plot_corner()





    '''test if model pre fit is similar to the spectrum, before fitting'''
    def _plot_forward(self, output_path: str = "forward_check.png"):
        self.obin = self.obs.create_binner()
        _, model_binned, _, _ = self.obin.bin_model(
            self.tm.model(self.obs.wavenumberGrid)
        )

        wl = self.obs.wavelengthGrid
        plt.figure(figsize=(8, 4.5))
        plt.errorbar(
            wl,
            self.obs.spectrum,
            yerr=self.obs.errorBar,
            fmt=".",
            markersize=3,
            elinewidth=0.8,
            alpha=0.8,
            label="Observed (Gapp+25)",
        )
        plt.plot(wl, model_binned, lw=1.5, color="tab:orange", label="Forward model")
        plt.xlim(wl.min(), wl.max())
        plt.xlabel(r"Wavelength [$\mu$m]")
        plt.ylabel(r"Transit depth [$(R_p/R_{\star})^2$]")
        plt.title(f"{self.planet_name} - Forward model check")
        plt.grid(True, alpha=0.2)
        plt.legend()
        plt.tight_layout()
        plt.savefig(Path(self.output_dir) / output_path)