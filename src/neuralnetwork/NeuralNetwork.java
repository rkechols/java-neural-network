package neuralnetwork;

import javafx.util.Pair;
import org.ejml.simple.SimpleMatrix;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public class NeuralNetwork {
    //data members
    private final int inputSize;
    private final int hiddenLayerSize;
    private final int outputSize;
    private final int numberOfLayers;
    private final double changeTolerance;
    private List<SimpleMatrix> weights;
    private List<SimpleMatrix> biases;
    private static final Random rand = new Random();

    //constructor
    public NeuralNetwork(int inputSize, int hiddenLayerSize, int outputSize, int hiddenLayers, double changeTolerance) {
        if(hiddenLayers < 2){
            throw new IllegalArgumentException("Number of hidden layers must be 2 or greater.");
        }
        this.inputSize = inputSize;
        this.hiddenLayerSize = hiddenLayerSize;
        this.outputSize = outputSize;
        this.numberOfLayers = hiddenLayers + 1;
        this.changeTolerance = changeTolerance;
        generateRandomLayers();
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
            List<SimpleMatrix> oldWeights = new ArrayList<>(weights.size());
            for(SimpleMatrix toCopy: weights){
                oldWeights.add(toCopy.copy());
            }
            List<SimpleMatrix> oldBiases = new ArrayList<>(biases.size());
            for(SimpleMatrix toCopy: biases){
                oldBiases.add(toCopy.copy());
            }

            //adjust the current weights and biases
            backPropogate(trainingDataList);

            //find the biggest change
            double biggestWeightChange = findMaxChange(oldWeights, weights);
            if(biggestWeightChange > biggestChange){
                biggestChange = biggestWeightChange;
            }
            double biggestBiasChange = findMaxChange(oldBiases, biases);
            if(biggestBiasChange > biggestChange){
                biggestChange = biggestBiasChange;
            }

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

        //d(C_0)/d(a_j,L) = 2(a_j,L - y_j)
        //d(a_j,L)/d(z_j,L) = e^(-z_j,L) * (1.0 + e^(-z_j,L))^-2
        //d(z_j,L)/d(w_j,k,L) = a_k,L-1
        //d(z_j,L)/d(b_k,L) = 1

        //TODO
    }

    //for a given input, calculate the output
    public SimpleMatrix calculate(SimpleMatrix inputVector){
        SimpleMatrix runningVector = inputVector;
        verifyInputVector(runningVector);
        for(int i = 0; i < weights.size(); i++) {
            //apply weights and biases
            SimpleMatrix weightsMatrix = weights.get(i);
            SimpleMatrix biasesVector = biases.get(i);
            runningVector = weightsMatrix.mult(runningVector).plus(biasesVector);
            //normalize each value in the resulting vector
            for(int j = 0; j < runningVector.numRows(); j++) {
                double newVal = normalize(runningVector.getIndex(j, 0));
                runningVector.set(j, 0, newVal);
            }
        }
        return runningVector;
    }

    //initialize the weights with random values
    private void generateRandomLayers(){
        weights = new ArrayList<>(numberOfLayers);
        biases = new ArrayList<>(numberOfLayers);
        //generate the first transition
        SimpleMatrix firstWeightMatrix = SimpleMatrix.random(hiddenLayerSize, inputSize, 0.0, 1.0, rand);
        weights.add(firstWeightMatrix);
        SimpleMatrix firstBiasesVector = SimpleMatrix.random(hiddenLayerSize, 1, 0.0, 1.0, rand);
        biases.add(firstBiasesVector);
        //generate the middle n-2 transitions
        for(int i = 1; i < numberOfLayers - 1; i++) {
            SimpleMatrix middleWeightMatrix = SimpleMatrix.random(hiddenLayerSize, hiddenLayerSize, 0.0, 1.0, rand);
            weights.add(middleWeightMatrix);
            SimpleMatrix middleBiasesVector = SimpleMatrix.random(hiddenLayerSize, 1, 0.0, 1.0, rand);
            biases.add(middleBiasesVector);
        }
        //generate the last transition
        SimpleMatrix lastWeightMatrix = SimpleMatrix.random(outputSize, hiddenLayerSize, 0.0, 1.0, rand);
        weights.add(lastWeightMatrix);
        SimpleMatrix lastBiasesVector = SimpleMatrix.random(outputSize, 1, 0.0, 1.0, rand);
        biases.add(lastBiasesVector);
    }

    //check that an input vector is the right size
    private void verifyInputVector(SimpleMatrix inputVector){
        if(inputVector.numCols() != 1){
            throw new IllegalArgumentException("The inputVector must be a vector, not a full matrix.");
        }
        if(inputVector.numRows() != inputSize){
            throw new IllegalArgumentException("The inputVector is of length " + inputVector.numRows() + " but " + inputSize + " was expected.");
        }
    }

    //check that an output vector is the right size
    private void verifyOutputVector(SimpleMatrix outputVector){
        if(outputVector.numCols() != 1){
            throw new IllegalArgumentException("The outputVector must be a vector, not a full matrix.");
        }
        if(outputVector.numRows() != outputSize){
            throw new IllegalArgumentException("The outputVector is of length " + outputVector.numRows() + " but " + outputSize + " was expected.");
        }
    }

    private static double normalize(double z){
        //if this function is change, it's derivitave needs to be re-calculated an re-incorporated into back-propogation
        return 1.0/(1.0 + Math.exp(-z));
    }

    private static double normalizerDerivitave(double z){
        return (Math.exp(-z) * Math.pow(1.0 + Math.exp(-z), -2.0));
    }
}
