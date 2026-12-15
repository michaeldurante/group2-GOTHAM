import numpy as np
import matplotlib.pyplot as plt
import yaml 
import taurex
import contextlib
import io


from taurex.temperature import Isothermal
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.model import TransmissionModel
from taurex.contributions import AbsorptionContribution
from taurex.optimizer import NestleOptimizer
from taurex.cache import OpacityCache, CIACache
from daneel.parameters import Parameters
from taurex.spectrum import ArraySpectrum



class AtmosphereRetrieval: 
    def __init__(self, p_dictionary:dict):
        self.xsecs_path = p_dictionary.get('dataset_path') 
        self.p_dictionary = p_dictionary
        self.planet_radius = p_dictionary.get('planet_radius')
        self.planet_mass = p_dictionary.get('planet_mass')
        self.star_radius = p_dictionary.get('star_radius')
        self.star_temperature = p_dictionary.get('star_temperature')
        self.temp = p_dictionary.get ('temp')
        self.fill_gases= p_dictionary.get ('fill_gases', ['H2','He'])
        self.fill_ratio= p_dictionary.get ('fill_ratio')
        self.gases= p_dictionary.get ('gases')
        self.abundances= p_dictionary.get ('abundances')
        self.nlayers= p_dictionary.get ('nlayers')
        #self.temperature_profile=....
        #self.pressure_profile=...
        self.num_live_points = p_dictionary.get('num_live_points')
        self.tol = p_dictionary.get('tol')



    def data_xsecs(self):
        OpacityCache().clear_cache()
        CIACache().set_cia_path(f"{self.xsecs_path}/cia/hitran")
        OpacityCache().set_opacity_path(f"{self.xsecs_path}/xsecs")



    def build_tm(self):
        self.iso_temp = Isothermal(T=self.temp)
        self.planet = Planet(
            planet_radius=self.planet_radius,) 
            #planet_mass=self.planet_mass)
        #self.star = BlackbodyStar(
            #temperature=self.star_temperature, 
            #radius=self.star_radius)

        self.chemistry = TaurexChemistry( 
            fill_gases=self.fill_gases, 
            ratio=self.fill_ratio)
        if self.gases and self.abundances:
            for molecule, mix_ratio in zip(self.gases, self.abundances): 
                self.chemistry.addGas(ConstantGas(molecule_name=molecule, mix_ratio=mix_ratio))
        elif self.gases:
            for molecule in self.gases:
                self.chemistry.addGas(ConstantGas(molecule_name=molecule, mix_ratio=1e-4))

        self.tm = TransmissionModel(
            planet=self.planet, 
            #star=self.star,
            temperature_profile=self.iso_temp, 
            chemistry=self.chemistry, 
            nlayers=self.nlayers 
        )
        self.tm.add_contribution(AbsorptionContribution()) 
        self.tm.build()
        



    def initialization(self):
        tm_model= getattr(self, "tm", None)
        pressure_prof = getattr(tm_model, "pressureProfile", None)
        temp_prof = getattr(tm_model, "temperatureProfile", None)

        if getattr(self, "chemistry", None) is not None:
            self.chemistry.initialize_chemistry(
                nlayers=self.nlayers,
                temperature_profile=temp_prof,
                pressure_profile=pressure_prof,
            )
        iso_t = getattr(self, "iso_temp", None)
        if iso_t is not None:
            iso_t.initialize_profile(planet=self.planet, nlayers=self.nlayers)



    def loading_data(self):
        spectrum_path = self.p_dictionary.get('spectrum_path', "WASP121b_assignment3_taskA_spectrum.dat")
        data = np.loadtxt(spectrum_path, comments="#")
        wl_um = data[:, 0]          # column 0: wavelength (um)
        transit_depth = data[:, 1]  # column 1: (Rp/Rs)^2
        err_depth = data[:, 2]      # coloumn 2: uncertainty 
        obs_array = np.column_stack([wl_um, transit_depth, err_depth])
        self.obs = ArraySpectrum(spectrum=obs_array)



    def optimization(self):
        self.optimizer = NestleOptimizer() #(self.num_live_points, self.tol)
        self.optimizer.set_observed(self.obs)
        self.optimizer.set_model(self.tm) 
        opt_cfg = self.p_dictionary.get('optimizer', {})
        live_pts = self.p_dictionary.get('num_live_points') or opt_cfg.get('num_live_points', 50)
        self.optimizer.num_live_points = int(live_pts)
        fit_params = self.p_dictionary.get('fit_parameters', {}) 
        for param_name, settings in fit_params.items(): 
            self.optimizer.enable_fit(param_name) 
            if 'bounds' in settings: 
                self.optimizer.set_boundary(param_name, settings['bounds']) 
            #if 'mode' in settings: 
                #optimizer.set_mode(param_name, settings['mode'])
        
        print('Fitting parameters:')
        for param in self.optimizer.fitting_parameters:
            print(f'  {param.fit_name}: bounds = {param.boundaries}')

        taurex.log.disableLogging()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.optimizer.fit()
        print("Complete optimization")





    def plot(self):
        for sol, optimized_map, optimized_value, values in self.optimizer.get_solution():
            self.optimizer.update_model(optimized_map)
        fit_info = values[1][1]

        print("Best-fit values:")
        for name, value in zip(self.optimizer.fit_names, optimized_value):
            sm = fit_info[name]["sigma_m"]
            sp = fit_info[name]["sigma_p"]
            if name == "log_H2O":
                linear_val = 10.0**value
                lin_m = linear_val - 10.0 ** (value - sm)
                lin_p = 10.0 ** (value + sp) - linear_val
                print(
                    f"  H2O = {linear_val:.4e} (-{lin_m:.2e} / +{lin_p:.2e}) \n  [log10: {value:.4f} (-{sm:.4f} / +{sp:.4f})]"
                )
            else:
                print(f"  {name} = {value:.4f} (-{sm:.2e} / +{sp:.2e})")

        wl_um = self.obs.spectrum[:, 0]
        transit_depth = self.obs.spectrum[:, 1]
        err_depth = self.obs.spectrum[:, 2]

        wl_grid = np.logspace(-0.4, 1.1, 1000)
        wngrid = np.sort(10000.0 / wl_grid)
        binner = SimpleBinner(wngrid=wngrid)


        bin_wn_c, bin_depth_c, _, _ = binner.bin_model(tm.model(wngrid=wngrid))
        wl_c = 10000.0 / bin_wn_c
        order_c = np.argsort(wl_c)
        wl_c = wl_c[order_c]
        bin_depth_c = bin_depth_c[order_c]

        order_a = np.argsort(wl_um)
        wl_a_src = wl_um[order_a]
        depth_a_src = transit_depth[order_a]
        err_a_src = err_depth[order_a]

        bin_edges = np.geomspace(wl_c[0], wl_c[-1], len(wl_c) + 1)
        sum_a, _ = np.histogram(wl_a_src, bins=bin_edges, weights=depth_a_src)
        sum_var_a, _ = np.histogram(wl_a_src, bins=bin_edges, weights=err_a_src**2)
        cnt_a, _ = np.histogram(wl_a_src, bins=bin_edges)

        bin_depth_a = np.where(cnt_a > 0, sum_a / cnt_a, np.nan)
        bin_err_a = np.where(cnt_a > 0, np.sqrt(sum_var_a) / cnt_a, np.nan)
        wl_a = np.sqrt(bin_edges[:-1] * bin_edges[1:])

        bin_depth_c_on_a = np.interp(wl_a, wl_c, bin_depth_c)
        diff = bin_depth_a - bin_depth_c_on_a
    
    
        output_file = self.p_dictionary.get('output_filename', 'retrieved_spectrum_binned.dat')
        data_to_save = np.column_stack([wl_a, bin_depth_a, bin_err_a, bin_depth_c_on_a, diff])
        np.savetxt(
            output_file, 
            data_to_save, 
            header="wl_um taskA_depth taskA_err taskC_fit_depth difference"
        )
    

 

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        ax1.errorbar(
            wl_a,
            bin_depth_a,
            yerr=bin_err_a,
            fmt=".",
            markersize=3,
            elinewidth=0.8,
            capsize=1.5,
            alpha=0.8,
            label="Task A synthetic model",
        )
        ax1.plot(wl_c, bin_depth_c, lw=1.8, label="Task C best fit")
        ax1.set_xscale("log")
        ax1.set_ylabel(r"Transit depth [$(R_p/R_{star})^2$]")
        ax1.set_title("WASP-121b — Task A vs. Task C")
        ax1.grid(True, which="both", alpha=0.2)
        ax1.legend(loc="upper left")

        ax2.axhline(0.0, color="black", lw=1, ls="--", alpha=0.7)
        ax2.errorbar(
            wl_a,
            diff,
            yerr=bin_err_a,
            fmt=".",
            markersize=3,
            elinewidth=0.8,
            capsize=1.5,
            alpha=0.8,
            color="tab:red",
        )
        ax2.set_xscale("log")
        ax2.set_xlabel(r"Wavelength [$\mu$m]")
        ax2.set_ylabel("Task A - Task C")
        ax2.grid(True, which="both", alpha=0.2)

        plt.tight_layout()
        plot_filename = self.p_dictionary.get('plot_filename', 'assignment3_taskC.png')
        plt.savefig(plot_filename, dpi=300)
        plt.show()


# salva txt task A
       

        

    def run(self):
        print('starting retrieval...')
        self.data_xsecs()
        print('build...')
        self.build_tm()
        print('initializing...')
        self.initialization()
        print('loading data...')
        self.loading_data()
        self.optimization()
        print('plotting...')
        self.plot()

  
imput = Parameters('yaml_parameters/retrieval_params.yaml')
retrieval= AtmosphereRetrieval(imput)
retrieval.run()


