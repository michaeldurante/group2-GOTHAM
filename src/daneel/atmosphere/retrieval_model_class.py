import numpy as np
import matplotlib.pyplot as plt
import yaml 

from taurex.temperature import Isothermal
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.model import TransmissionModel
from taurex.contributions import AbsorptionContribution
from taurex.spectrum import ObservedSpectrum
from taurex.optimizer import NestleOptimizer
from taurex.cache import OpacityCache, CIACache
from daneel.parameters import Parameters



class AtmosphereRetrieval: 
    def __init__(self, p_dictionary:dict):
        self.xsecs_path = p_dictionary.get('dataset_path') 
        self.planet_radius = p_dictionary.get('planet_radius')
        self.planet_mass = p_dictionary.get('planet_mass')
        self.star_radius = p_dictionary.get('star_radius')
        self.star_temperature = p_dictionary.get('star_temperature')
        self.temp = p_dictionary.get ('temp')
        self.fill_gases= p_dictionary.get ('fill_gases', ['H2','He'])
        self.fill_ratio= p_dictionary.get ('fill_ratio')
        self.gases= p_dictionary.get ('gases')
        self.abundances= p_dictionary.get ('abundances')


    def data_xsecs(self):
        OpacityCache().clear_cache()
        CIACache().set_cia_path(f"{self.xsecs_path}/cia/hitran")
        OpacityCache().set_opacity_path(f"{self.xsecs_path}/xsecs")

    def build_tm(self):
        iso_temp = Isothermal(temp=self.temp)
        planet = Planet(
            planet_radius=self.planet_radius, 
            planet_mass=self.planet_mass)
        star = BlackbodyStar(
            temperature=self.star_temperature, 
            radius=self.star_radius)
    
    
        
#daneel -i path/to/yaml/file 

    def run(self):
        self.data_xsecs()
        self.build_tm()

        #Upload the spectrum
        spectrum_path = self.retrieval_params['spectrum_path']
        obs = ObservedSpectrum(spectrum_path)

        #Upload star and planet parameters
        star_params = self.retrieval_params['star']
        star= BlackbodyStar(
            radius=star_params['radius'], 
            temperature=star_params['temperature']
        )
        
        planet_params = self.retrieval_params['planet']
        planet= Planet(
            planet_radius=planet_params['planet_radius'], 
            planet_mass=planet_params['planet_mass']
        )

        #Upoload temperature profile and chemistry
        model_params=self.retrieval_params['model']
        temperature_profile= Isothermal(
            temp=model_params['temperature']
        )
        chemistry = TaurexChemistry( 
            fill_gases=self.fill_gases, 
            ratio=self.fill_ratio)
        for molecule in zip(self.gases, self.abundances): 
            chemistry.addGas(ConstantGas(molecule_name=molecule, mix_ratio=1e-4))


        tm = TransmissionModel(
            planet=planet, 
            star=star,
            temperature_profile=temperature_profile, 
            chemistry=chemistry, 
            nlayers=100 
        )
        #Adding to the model the absorption contribution and building the model
        tm.add_contribution(AbsorptionContribution()) 
        tm.build() 



        #Optimizazion
        optimizer = NestleOptimizer(num_live_points=50, tol=0.5) #self.
        optimizer.set_model(tm) 
        optimizer.set_observed(obs)
        fit_params = self.retrieval_params.get('fit_parameters', {}) 
        for param_name, settings in fit_params.items(): 
            optimizer.enable_fit(param_name) 
            if 'bounds' in settings: 
                optimizer.set_boundary(param_name, settings['bounds']) 
            if 'mode' in settings: 
                optimizer.set_mode(param_name, settings['mode'])

        print("Avvio dell'ottimizzazione") 
        optimizer.fit() 
        print("Retrieval completato!")


        #Save retried spectrum
        retrieved_spectrum = tm.model()  
        output_file = self.retrieval_params['output_filename'] 
        data_to_save = np.column_stack([ 
            obs.wavenumberGrid, 
            retrieved_spectrum[1], 
            obs.errorBar 
        ])
        np.savetxt(output_file, data_to_save, header="wavelength transit_depth error") 

imput = Parameters('yaml_parameters/retrieval_params.yaml')
retrieval= AtmosphereRetrieval(imput)
retrieval.run()


