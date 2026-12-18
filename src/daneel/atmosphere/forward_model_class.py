import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import random

import taurex.log
taurex.log.disableLogging()

from taurex.cache import OpacityCache,CIACache

from taurex.temperature import Isothermal
from taurex.temperature import Guillot2010
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.chemistry import TaurexChemistry
from taurex.chemistry import ConstantGas
from taurex.model import TransmissionModel
from taurex.contributions import AbsorptionContribution


class ForwardModel:
    def __init__(self, p_dictionary: dict):
        self.chemistry_path = p_dictionary.get('dataset_path')
        self.temperature_profile = p_dictionary.get('temperature_profile', 'Isothermal')
        self.equilib_temp = p_dictionary.get('equilibrium_temperature')
        self.planet_radius = p_dictionary.get('planet_radius')
        self.planet_mass = p_dictionary.get('planet_mass')
        self.star_temp = p_dictionary.get('star_temperature')
        self.star_radius = p_dictionary.get('star_radius')
        self.fill_gases = p_dictionary.get('fill_gases', ['H2','He'])
        self.fill_ratio = p_dictionary.get('fill_ratio', 0.172)
        self.gases = p_dictionary.get('gases', [])
        if not 'abundances' in p_dictionary:
            print('Random abundances will be sampled between 1e-2 and 1e-8. Add key "abundances" in the yaml file to use some specific values.')
        random_abundances = [10 ** random.uniform(-8,-2) for _ in range(len(self.gases))]
        self.abundances = p_dictionary.get('abundances', random_abundances)
        self.atm_min_pressure = p_dictionary.get('atm_min_pressure', 1e-3)
        self.atm_max_pressure = p_dictionary.get('atm_max_pressure', 1e6)
        self.n_layers = p_dictionary.get('n_layers', 100)
        self.output_file_dat = p_dictionary.get('output_file_dat', 'forward_model.dat')
        self.output_dir = p_dictionary.get('output_dir', 'outputs/forward_model')

        if len(self.gases) != len(self.abundances):
            raise ValueError('Gases and abundances keys in the yaml file must have the same size!')
        
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)


    def load_xsecs(self):
        OpacityCache().clear_cache()
        CIACache().set_cia_path(f"{self.chemistry_path}/cia/hitran")
        OpacityCache().set_opacity_path(f"{self.chemistry_path}/xsecs")


    def build_model(self):
        self.temperature_profile = self.temperature_profile.lower()
        if self.temperature_profile == 'isothermal':
            temp_profile = Isothermal(T=self.equilib_temp)
        elif (self.temperature_profile == 'guillot') | (self.temperature_profile == 'guillot2010'):
            temp_profile = Guillot2010(T_irr=self.equilib_temp)
        else:
            raise ValueError('Invalid temperature profile, look at README for supported profiles.')

        planet = Planet(planet_radius=self.planet_radius, planet_mass=self.planet_mass)
        star = BlackbodyStar(temperature=self.star_temp, radius=self.star_radius)

        chemistry = TaurexChemistry(fill_gases=self.fill_gases, ratio=self.fill_ratio)
        for mol, vmr in zip(self.gases, self.abundances):
            chemistry.addGas(ConstantGas(molecule_name=mol, mix_ratio=vmr))

        self.tm = TransmissionModel(planet=planet,
                                    temperature_profile=temp_profile,
                                    chemistry=chemistry,
                                    star=star,
                                    atm_min_pressure=self.atm_min_pressure,
                                    atm_max_pressure=self.atm_max_pressure,
                                    nlayers=self.n_layers)

        self.tm.add_contribution(AbsorptionContribution())
        self.tm.build()

        self.res = self.tm.model()


    def save_spectrum(self):
        native_grid, rprs, tau, _ = self.res
        wl_um = 10000.0 / native_grid
        sort_idx = np.argsort(wl_um)

        wl_sorted = wl_um[sort_idx]
        depth_sorted = rprs[sort_idx]
        err_sorted = np.full_like(depth_sorted, 1e-5)

        dat_filename = self.output_dir / self.output_file_dat
        np.savetxt(
            dat_filename,
            np.column_stack((wl_sorted, depth_sorted, err_sorted)),
            header='wavelength_um transit_depth_(Rp/Rs)^2 uncertainty',
            fmt="%.8e",
        )


    def save_binned_plot(self, output_file):
        from taurex.binning import SimpleBinner
        binned_fig = plt.figure()

        #Make a logarithmic grid
        wngrid = np.sort(10000/np.logspace(-0.4,1.1,1000))
        bn = SimpleBinner(wngrid=wngrid)

        bin_wn, bin_rprs,_,_  = bn.bin_model(self.tm.model(wngrid=wngrid))

        png_filename = self.output_dir / output_file
        plt.plot(10000./bin_wn,bin_rprs)
        plt.xscale('log')
        plt.xlabel(r'Wavelength [$\mu$m]')
        plt.ylabel('Transit depth [$(R_p/R_{star})^2$]')

        plt.title('Synthetic Transmission Spectrum')
        plt.grid(True, which='both', alpha=0.2)

        plt.tight_layout()
        plt.savefig(png_filename, dpi=150)
        plt.close(binned_fig)


    def main(self):
        self.load_xsecs()
        self.build_model()
        self.save_spectrum()
        print(f'Ouput files saved in {self.output_dir}')