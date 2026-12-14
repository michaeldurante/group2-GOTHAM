import argparse
from datetime import datetime, timezone
from daneel.parameters import Parameters

def main():
    parser = argparse.ArgumentParser(description="Model and analyse exoplanet transits.")

    parser.add_argument(
        "-i",
        "--input",
        dest="input_file",
        type=str,
        required=True,
        help="Input par file to pass",
    )

    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("-t", "--transit", nargs='?', const=True, default=None, choices=['show', 'est'], help="Plot a transit light curve")
    actions.add_argument("-d", "--detect", nargs='?', const=True, default=None, choices=['rf', 'cnn'], help="Run exoplanet detection (use '-d rf' or '--detection rf' for Random Forest and '-d cnn' for Convolutional Neural Network)")
    actions.add_argument("-a", "--atmosphere", nargs='?', const=True, default=None, choices=['model', 'retrieve'], help="Run atmospheric characterisation (creation )")
    actions.add_argument("--dream", action='store_true', help='Run Generative Adversarial Network and generate sample light curves')
    parser.add_argument("-o", "--output", default=None, help="Output image for --transit")
    
    args = parser.parse_args()

    """Launch Daneel"""
    if args.transit not in ('show','est'):
        start = datetime.now(timezone.utc)

    input_pars = Parameters(args.input_file).params
    show_plot = False

    if args.transit:
        from daneel.detection import TransitClass
        transit = TransitClass(input_pars)
        if args.transit in ('show','est'):
            show_plot = True
            if args.transit == 'est':
                transit.get_transit_depth()
        transit.plot_transit(show_plot, args.output)
    elif args.detect == True:
        parser.error("Use -d rf or -d cnn to specify the detection method")
    elif args.detect == "rf":
        from daneel.detection import RandomForestDetection
        rf = RandomForestDetection(input_pars)
        rf.main()
    elif args.detect == 'cnn':
        from daneel.detection import ConvolutionalNeuralNetwork
        cnn = ConvolutionalNeuralNetwork(input_pars)
        cnn.main()
    elif args.dream:
        from daneel.dream import GenerativeAdversarialNetwork
        gan = GenerativeAdversarialNetwork(input_pars)
        gan.train()
        gan.generate_and_plot(args.output)
    elif args.atmosphere == True:
        parser.error("Use -a model or -a retrieve to specify what you want")
    elif args.atmosphere == 'model':
        from daneel.atmosphere import ForwardModel
        model = ForwardModel(input_pars)
        model.main()
    elif args.atmosphere == 'retrieve':
        from daneel.atmosphere import AtmosphereRetrieval
        r_model= AtmosphereRetrieval(input_pars)
        r_model.run()

    if args.transit not in ('show','est'):
        finish = datetime.now(timezone.utc)
        print(f"Daneel completed in {(finish - start).total_seconds():.2f}s")


if __name__ == "__main__":
    main()