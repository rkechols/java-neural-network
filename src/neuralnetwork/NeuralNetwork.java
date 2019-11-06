package neuralnetwork;

import javafx.util.Pair;
import org.ejml.simple.SimpleMatrix;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public class NeuralNetwork {
    //data members
    private NNParameters parameters;

    private final double changeTolerance;
    private static final Random rand = new Random();

    //constructor
    public NeuralNetwork(int inputSize, int hiddenLayerSize, int outputSize, int hiddenLayers, double changeTolerance) {
        if(hiddenLayers < 2){
            throw new IllegalArgumentException("Number of hidden layers must be 2 or greater.");
        }
        //by passing a Random object into the constructor, it will be initialized with random values
        parameters = new NNParameters(inputSize, hiddenLayerSize, outputSize, hiddenLayers+1, rand);
        this.changeTolerance = changeTolerance;
    }

    //train a single input to its desired output
    private double calculateError(SimpleMatrix input, SimpleMatrix output){
        //verify valid data to train on
        verifyInputVector(input);
        verifyOutputVector(output);
        //figure out what the network gets right now
        SimpleMatrix actualOutput = calculate(input);
        //calculate the square of the difference
        return actualOutput.minus(output).elementPower(2.0).elementSum();
    }

    //train a list of inputs and outputs
    public void train(List<Pair<SimpleMatrix, SimpleMatrix>> trainingDataList){
        //for fun:
        double averageCost = costFunction(trainingDataList);
        System.out.println("averageCost = " + averageCost);

        //use back-propogation to correct our weights and biases until all changes are very small
        double biggestChange;
        do {
            biggestChange = 0.0;
            //copy weights and biases for comparison
            List<SimpleMatrix> oldWeights = new ArrayList<>(parameters.weights.size());
            for(SimpleMatrix toCopy: parameters.weights){
                oldWeights.add(toCopy.copy());
            }
            List<SimpleMatrix> oldBiases = new ArrayList<>(parameters.biases.size());
            for(SimpleMatrix toCopy: parameters.biases){
                oldBiases.add(toCopy.copy());
            }

            //adjust the current weights and biases
            backPropogate(trainingDataList);

            //find the biggest change
            double biggestWeightChange = findMaxChange(oldWeights, parameters.weights);
            if(biggestWeightChange > biggestChange){
                biggestChange = biggestWeightChange;
            }
            double biggestBiasChange = findMaxChange(oldBiases, parameters.biases);
            if(biggestBiasChange > biggestChange){
                biggestChange = biggestBiasChange;
            }

            System.out.println("biggestChange = " + biggestChange);
        } while(biggestChange > changeTolerance);
    }

    private static double findMaxChange(List<SimpleMatrix> oldValues, List<SimpleMatrix> newValues){
        double biggestChange = 0.0;
        for(int i = 0; i < newValues.size(); i++) {
            SimpleMatrix oldMatrix = oldValues.get(i);
            SimpleMatrix newMatrix = newValues.get(i);
            SimpleMatrix diffMatrix = oldMatrix.minus(newMatrix);
            double localMax = diffMatrix.elementMaxAbs();
            if(localMax > biggestChange){
                biggestChange = localMax;
            }
        }
        return biggestChange;
    }

    private double costFunction(List<Pair<SimpleMatrix, SimpleMatrix>> trainingDataList){
        //calculate the current errors for the given training data
        double costSum = 0.0;
        int exceptionCount = 0;
        for(Pair<SimpleMatrix, SimpleMatrix> dataPair: trainingDataList) {
            try {
                //calculate the network's current error vector for this pair
                costSum += calculateError(dataPair.getKey(), dataPair.getValue());
            }
            catch(IllegalArgumentException e){
                //unable to use the given pair of input and output
                exceptionCount++;
                System.err.println(e.toString());
                System.err.println("Training datum could not be used. Continuing...");
            }
        }
        System.out.printf("Training data pairs rejected: %d\n", exceptionCount);
        return costSum / (trainingDataList.size() - exceptionCount);
    }

    private void backPropogate(List<Pair<SimpleMatrix, SimpleMatrix>> trainingDataList){
        //gradient for weight at row j, column k, in the matrix indicated by L, is found by this expression:
        //d(z_j,L)/d(w_j,k,L) * d(a_j,L)/d(z_j,L) * d(C_0)/d(a_j,L)

        //gradient for bias at row j, in the bias vector indicated by L, is found by this expression:
        //d(z_j,L)/d(b_k,L) * d(a_j,L)/d(z_j,L) * d(C_0)/d(a_j,L)

        //d(C_0)/d(a_j,L) = 2(a_j,L - y_j)                              costByActivation
        //d(a_j,L)/d(z_j,L) = e^(-z_j,L) * (1.0 + e^(-z_j,L))^-2        activationByWeightedSum
        //d(z_j,L)/d(w_j,k,L) = a_k,L-1                                 weightedSumByWeight
        //d(z_j,L)/d(b_k,L) = 1                                         weightedSumByBias

        //establish a sum "gradient vector" starting with 0.0 in every slot
        NNParameters sumGradientVector = new NNParameters(parameters.inputSize, parameters.hiddenLayerSize, parameters.outputSize, parameters.numberOfLayers);

        for(Pair<SimpleMatrix, SimpleMatrix> trainingPair: trainingDataList) {
            SimpleMatrix input = trainingPair.getKey();
            SimpleMatrix desiredOutput = trainingPair.getValue();

            //run the input through to get the activation values and weighted sums in each layer
            List<SimpleMatrix> weightedSums = new ArrayList<>(parameters.weights.size());
            List<SimpleMatrix> activationVectors = new ArrayList<>(parameters.weights.size()+1);

            verifyInputVector(input);
            weightedSums.add(input);
            activationVectors.add(input);
            SimpleMatrix runningVector = input;
            for(int i = 0; i < parameters.weights.size(); i++) {
                //apply weights and biases
                SimpleMatrix weightsMatrix = parameters.weights.get(i);
                SimpleMatrix biasesVector = parameters.biases.get(i);
                runningVector = weightsMatrix.mult(runningVector).plus(biasesVector);
                weightedSums.add(runningVector.copy());
                //normalize each value in the resulting vector
                for(int j = 0; j < runningVector.numRows(); j++) {
                    double newVal = normalize(runningVector.get(j));
                    runningVector.set(j, newVal);
                }
                activationVectors.add(runningVector);
            }

            //create a place to store the gradient vector
            NNParameters gradientVector = new NNParameters(parameters.inputSize, parameters.hiddenLayerSize, parameters.outputSize, parameters.numberOfLayers);

            //calculate the first delta vector
            SimpleMatrix firstDeltaVector = new SimpleMatrix(parameters.outputSize, 1);
            SimpleMatrix lastWeightedSum = weightedSums.get(weightedSums.size()-1);
            for (int j = 0; j < parameters.outputSize; j++) {
                double costByActivation = 2 * (runningVector.get(j) - desiredOutput.get(j));
                firstDeltaVector.set(j, costByActivation * normalizerDerivitave(lastWeightedSum.get(j)));
            }
            //apply corrections
            for(int j = 0; j < firstDeltaVector.numRows(); j++) {
                //apply the delta vector to the biases
                gradientVector.setBiasValue(parameters.biases.size()-1, j, firstDeltaVector.get(j));
                //apply the delta vector * previous activation to the weights
                SimpleMatrix previousActivations = activationVectors.get(parameters.biases.size()-1);
                for(int k = 0; k < previousActivations.numRows(); k++) {
                    double activationTimesDelta = previousActivations.get(k) * firstDeltaVector.get(j);
                    gradientVector.setWeightValue(parameters.weights.size()-1, j, k, activationTimesDelta);
                }
            }

            //calculate previous delta vectors
            SimpleMatrix previousDelta = firstDeltaVector;
            for(int l = parameters.numberOfLayers - 1; l >= 1; l--) {
                SimpleMatrix theseWeights = parameters.weights.get(l);
                SimpleMatrix theseWeightedSums = weightedSums.get(l);
                //create a place for the next delta vector
                SimpleMatrix nextDeltaVector = new SimpleMatrix(theseWeights.numCols(), 1);
                //calculate the next delta vector
                SimpleMatrix weightsTransposeByPreviousDelta = theseWeights.transpose().mult(previousDelta);
                for(int j = 0; j < theseWeightedSums.numRows(); j++) {
                    double sigmaPrimeZ = normalizerDerivitave(theseWeightedSums.get(j));
                    nextDeltaVector.set(j, weightsTransposeByPreviousDelta.get(j) * sigmaPrimeZ);
                }
                //apply corrections
                for(int j = 0; j < nextDeltaVector.numRows(); j++) {
                    //apply the delta vector to the biases
                    gradientVector.setBiasValue(l-1, j, nextDeltaVector.get(j));
                    //apply the delta vector * previous activation to the weights
                    SimpleMatrix previousActivations = activationVectors.get(l-1);
                    for(int k = 0; k < previousActivations.numRows(); k++) {
                        double activationTimesDelta = previousActivations.get(k) * nextDeltaVector.get(j);
                        gradientVector.setWeightValue(l-1, j, k, activationTimesDelta);
                    }
                }
                //prepare for the next iteration
                previousDelta = nextDeltaVector;
            }

            //add this one to the sum
            sumGradientVector = sumGradientVector.plus(gradientVector);
        }

        //divide each value in the "gradient vector" by the size of the trainingDataList to get the average
        NNParameters averageGradient = sumGradientVector.divide(trainingDataList.size());

        //use the average gradient from training data to correct our neural network
        parameters = parameters.minus(averageGradient);
    }

    //for a given input, calculate the output
    public SimpleMatrix calculate(SimpleMatrix inputVector){
        SimpleMatrix runningVector = inputVector;
        verifyInputVector(runningVector);
        for(int i = 0; i < parameters.weights.size(); i++) {
            //apply weights and biases
            SimpleMatrix weightsMatrix = parameters.weights.get(i);
            SimpleMatrix biasesVector = parameters.biases.get(i);
            runningVector = weightsMatrix.mult(runningVector).plus(biasesVector);
            //normalize each value in the resulting vector
            for(int j = 0; j < runningVector.numRows(); j++) {
                double newVal = normalize(runningVector.get(j));
                runningVector.set(j, newVal);
            }
        }
        return runningVector;
    }

    //check that an input vector is the right size
    private void verifyInputVector(SimpleMatrix inputVector){
        if(inputVector.numCols() != 1){
            throw new IllegalArgumentException("The inputVector must be a vector, not a full matrix.");
        }
        if(inputVector.numRows() != parameters.inputSize){
            throw new IllegalArgumentException("The inputVector is of length " + inputVector.numRows() + " but " + parameters.inputSize + " was expected.");
        }
    }

    //check that an output vector is the right size
    private void verifyOutputVector(SimpleMatrix outputVector){
        if(outputVector.numCols() != 1){
            throw new IllegalArgumentException("The outputVector must be a vector, not a full matrix.");
        }
        if(outputVector.numRows() != parameters.outputSize){
            throw new IllegalArgumentException("The outputVector is of length " + outputVector.numRows() + " but " + parameters.outputSize + " was expected.");
        }
    }

    private static double normalize(double z){
        //if this function is changed, its derivitave needs to be re-calculated an re-incorporated into back-propogation
        return 1.0/(1.0 + Math.exp(-z));
    }

    private static double normalizerDerivitave(double z){
        return (Math.exp(-z) * Math.pow(1.0 + Math.exp(-z), -2.0));
    }
}
