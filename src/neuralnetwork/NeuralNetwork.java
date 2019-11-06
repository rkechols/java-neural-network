package neuralnetwork;

import javafx.util.Pair;
import org.ejml.simple.SimpleMatrix;
import java.util.ArrayList;
import java.util.LinkedList;
import java.util.List;
import java.util.Random;

public class NeuralNetwork {
    //data members
    private final int inputSize;
    private final int outputSize;
    private final int numberOfLayers;
    private List<SimpleMatrix> layers;
    private static final Random rand = new Random();

    //constructor
    public NeuralNetwork(int inputSize, int outputSize, int numberOfLayers) {
        this.inputSize = inputSize;
        this.outputSize = outputSize;
        this.numberOfLayers = numberOfLayers;
        generateRandomLayers();
    }

    //train a single input to its desired output
    private SimpleMatrix calculateError(SimpleMatrix input, SimpleMatrix output){
        //verify valid data to train on
        verifyInputVector(input);
        verifyOutputVector(output);
        //figure out what the network gets right now
        SimpleMatrix actualOutput = calculate(input);
        //calculate the square of the difference
        return actualOutput.minus(output).elementPower(2.0);
    }

    //train a list of inputs and outputs
    public void train(List<Pair<SimpleMatrix, SimpleMatrix>> trainingDataList){
        //calculate the current errors for the given training data
        List<SimpleMatrix> errorVectors = new ArrayList<>(trainingDataList.size());
        int exceptionCount = 0;
        for(Pair<SimpleMatrix, SimpleMatrix> dataPair: trainingDataList) {
            try {
                //calculate the network's current error vector for this pair
                SimpleMatrix errorVector = calculateError(dataPair.getKey(), dataPair.getValue());
                errorVectors.add(errorVector);
            }
            catch(IllegalArgumentException e){
                //unable to use the given pair of input and output
                exceptionCount++;
                System.err.println(e.toString());
                System.err.println("Training datum could not be used. Continuing...");
            }
        }
        if(errorVectors.isEmpty()){
            System.err.println("There were no usable data pairs to train the network.");
            return;
        }
        //average the error vectors
        SimpleMatrix sumVector = errorVectors.get(0);
        for (int i = 1; i < errorVectors.size(); i++) {
            sumVector = sumVector.plus(errorVectors.get(i));
        }
        SimpleMatrix averageError = sumVector.divide(errorVectors.size());
        //TODO: use the average error vector and the negative gradient of the error function to calculate a correction to our layers

        System.out.printf("Training complete with %d data pairs rejected.\n", exceptionCount);
    }

    //for a given input, calculate the output
    public SimpleMatrix calculate(SimpleMatrix inputVector){
        verifyInputVector(inputVector);
        for(SimpleMatrix layer: layers){
            inputVector = layer.mult(inputVector);
        }
        return inputVector;
    }

    //initialize the layers with random values
    private void generateRandomLayers(){
        layers = new ArrayList<>(numberOfLayers);
        //generate the first n-1 layers
        for(int i = 0; i < numberOfLayers - 1; i++) {
            SimpleMatrix layer = SimpleMatrix.random(inputSize, inputSize, 0.0, 1.0, rand);
            layers.add(layer);
        }
        //generate the last layer
        SimpleMatrix layer = SimpleMatrix.random(outputSize, inputSize, 0.0, 1.0, rand);
        layers.add(layer);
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
        if(outputVector.numRows() != inputSize){
            throw new IllegalArgumentException("The outputVector is of length " + outputVector.numRows() + " but " + outputSize + " was expected.");
        }
    }
}
