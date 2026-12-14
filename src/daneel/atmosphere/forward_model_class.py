import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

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
        self.abundances = p_dictionary.get('abundances', np.empty(len(self.gases)))
        self.atm_min_pressure = p_dictionary.get('atm_min_pressure', 1e-3)
        self.atm_max_pressure = p_dictionary.get('atm_max_pressure', 1e6)
        self.n_layers = p_dictionary.get('n_layers', 100)
        self.output_file_dat = p_dictionary.get('output_file_dat', 'forward_model.dat')
        self.output_dir = p_dictionary.get('output_dir', 'outputs/forward_model')

        if len(self.gases) != len(self.abundances):
            raise ValueError('Gases and abundances in the yaml file must have the same size')
        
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
            raise ValueError('Invalid temperature profile, look at README for accepted profiles.')

        planet = Planet(planet_radius=self.planet_radius, planet_mass=self.planet_mass)
        star = BlackbodyStar(temperature=self.star_temp, radius=self.star_radius)

        chemistry = TaurexChemistry(fill_gases=self.fill_gases, ratio=self.fill_ratio)
        for mol, vmr in zip(self.gases, self.abundances):
            chemistry.addGas(ConstantGas(molecule_name=mol, mix_ratio=vmr))

        tm = TransmissionModel(planet=planet,
                                    temperature_profile=temp_profile,
                                    chemistry=chemistry,
                                    star=star,
                                    atm_min_pressure=self.atm_min_pressure,
                                    atm_max_pressure=self.atm_max_pressure,
                                    nlayers=self.n_layers)

        tm.add_contribution(AbsorptionContribution())
        tm.build()

        self.res = tm.model()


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
        # full_fig = plt.figure()
        # plt.plot(np.log10(10000/native_grid),rprs)
        # plt.show()


    def main(self):
        self.load_xsecs()
        self.build_model()
        self.save_spectrum()