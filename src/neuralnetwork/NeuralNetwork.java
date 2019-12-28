package neuralnetwork;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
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
    private SimpleMatrix calculateError(SimpleMatrix input, SimpleMatrix desiredOutput){
        //verify valid data to train on
        verifyInputVector(input);
        verifyOutputVector(desiredOutput);
        //figure out what the network gets right now
        SimpleMatrix actualOutput = calculate(input);
        //calculate the square of the difference
        return desiredOutput.minus(actualOutput).elementPower(2.0);
    }

    private SimpleMatrix calculateErrorDerivative(SimpleMatrix actualOutput, SimpleMatrix desiredOutput){
        return actualOutput.minus(desiredOutput).scale(-2.0);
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

            //make sure the cost is going down
            double cost = costFunction(trainingDataList);
            System.out.println("cost = " + cost);

            //find the biggest change
            double biggestWeightChange = findMaxChange(oldWeights, parameters.weights);
            if(biggestWeightChange > biggestChange){
                biggestChange = biggestWeightChange;
            }
            double biggestBiasChange = findMaxChange(oldBiases, parameters.biases);
            if(biggestBiasChange > biggestChange){
                biggestChange = biggestBiasChange;
            }

            //System.out.println("biggestChange = " + biggestChange);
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
                costSum += calculateError(dataPair.getKey(), dataPair.getValue()).elementSum();
            }
            catch(IllegalArgumentException e){
                //unable to use the given pair of input and output
                exceptionCount++;
                System.err.println(e.toString());
                System.err.println("Training datum could not be used. Continuing...");
            }
        }
        //System.out.printf("Training data pairs rejected: %d\n", exceptionCount);
        return costSum / (trainingDataList.size() - exceptionCount);
    }

    private void backPropogate(List<Pair<SimpleMatrix, SimpleMatrix>> trainingDataList){
        final int L = parameters.numberOfLayers;
        //establish a sum "gradient vector" starting with 0.0 in every slot
        NNParameters sumGradientVector = new NNParameters(parameters.inputSize, parameters.hiddenLayerSize, parameters.outputSize, L);

        for(Pair<SimpleMatrix, SimpleMatrix> trainingPair: trainingDataList) {
            SimpleMatrix input = trainingPair.getKey();
            SimpleMatrix desiredOutput = trainingPair.getValue();

            //run the input through to get the activation values and weighted sums in each layer
            List<SimpleMatrix> beforeNormalizedZ = new ArrayList<>(L);
            List<SimpleMatrix> activationA = new ArrayList<>(L+1);

            verifyInputVector(input);
            SimpleMatrix runningVector = input;
            activationA.add(runningVector);
            for(int i = 0; i < L; i++) {
                //apply weights and biases
                SimpleMatrix weightsMatrix = parameters.weights.get(i);
                SimpleMatrix biasesVector = parameters.biases.get(i);
                SimpleMatrix temp = weightsMatrix.mult(runningVector).plus(biasesVector);
                beforeNormalizedZ.add(temp);
                runningVector = temp.copy();
                //normalize each value in the resulting vector
                for(int j = 0; j < temp.numRows(); j++) {
                    double newVal = normalize(temp.get(j));
                    runningVector.set(j, newVal);
                }
                activationA.add(runningVector);
            }
            SimpleMatrix finalResult = runningVector; // = activationA.get(L);

            //calculate the final f'
            SimpleMatrix finalBeforeNormalizedZ = beforeNormalizedZ.get(L-1);
            SimpleMatrix fPrimeL = normalizerDerivitave(finalBeforeNormalizedZ);

            //create a place to store the gradient vector
            NNParameters gradientVector = new NNParameters(parameters.inputSize, parameters.hiddenLayerSize, parameters.outputSize, L);

            //each delta vector roughly corresponds to a z vector
            //calculate the first delta vector
            SimpleMatrix firstDeltaVector = calculateErrorDerivative(finalResult, desiredOutput).elementMult(fPrimeL);
            //apply as a correction to the last set of biases
            for(int row = 0; row < firstDeltaVector.numRows(); row++){
                gradientVector.setBiasValue(L-1, row, firstDeltaVector.get(row));
            }
            //calculate this part of the weight gradient from the delta vector
            SimpleMatrix firstWeightGradient = firstDeltaVector.mult(activationA.get(L-1).transpose());
            //save thisGradient into to overall vector
            for(int row = 0; row < firstWeightGradient.numRows(); row++){
                for(int col = 0; col < firstWeightGradient.numCols(); col++){
                    gradientVector.setWeightValue(L-1, row, col, firstWeightGradient.get(row, col));
                }
            }

            //calculate previous delta vectors and gradient
            SimpleMatrix currentDelta = firstDeltaVector;
            for(int l = L-2; l >= 0; l--) { //l represents the index of the delta we are about to find
                SimpleMatrix thisWeightsMatrix = parameters.weights.get(l+1);
                SimpleMatrix thisBeforeNormalizedZ = beforeNormalizedZ.get(l);
                SimpleMatrix thisActivationA = activationA.get(l);

                SimpleMatrix weightsTransposeByPreviousDelta = thisWeightsMatrix.transpose().mult(currentDelta);
                //calculate the f' vector at this layer
                SimpleMatrix fPrimeVector = normalizerDerivitave(thisBeforeNormalizedZ);

                //calculate the next delta vector
                currentDelta = weightsTransposeByPreviousDelta.elementMult(fPrimeVector);
                //apply as a correction to this set of biases
                for(int row = 0; row < currentDelta.numRows(); row++){
                    gradientVector.setBiasValue(l, row, currentDelta.get(row));
                }

                //calculate this part of the weight gradient from the delta vector
                SimpleMatrix thisWeightGradient = currentDelta.mult(thisActivationA.transpose());
                //apply as a correction to this set of weights
                for(int row = 0; row < thisWeightGradient.numRows(); row++){
                    for(int col = 0; col < thisWeightGradient.numCols(); col++){
                        gradientVector.setWeightValue(l, row, col, thisWeightGradient.get(row, col));
                    }
                }
            }

            //add this one to the sum
            sumGradientVector = sumGradientVector.plus(gradientVector);
        }

        //divide each value in the "gradient vector" by the size of the trainingDataList to get the average
        NNParameters averageGradient = sumGradientVector.divide(trainingDataList.size());

        //use the average gradient from training data to correct our neural network
        parameters = parameters.plus(averageGradient);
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

    private static SimpleMatrix normalizerDerivitave(SimpleMatrix matrix){
        SimpleMatrix toReturn = new SimpleMatrix(matrix.numRows(), matrix.numCols());
        for(int row = 0; row < matrix.numRows(); row++){
            for(int col = 0; col < matrix.numCols(); col++){
                toReturn.set(row, col, normalizerDerivitave(matrix.get(row, col)));
            }
        }
        return toReturn;
    }

    public String serialize(){
        Gson gson = new GsonBuilder().setPrettyPrinting().create();
        return gson.toJson(this);
    }

    public static NeuralNetwork deserialize(String jsonNeuralNetwork){
        Gson gson = new Gson();
        return gson.fromJson(jsonNeuralNetwork, NeuralNetwork.class);
    }

    public static double runTests(List<Pair<SimpleMatrix, SimpleMatrix>> testingData, NeuralNetwork nn){
        int successCount = 0;
        int totalCount = 0;
        for(Pair<SimpleMatrix, SimpleMatrix> testingDatum : testingData) {
            SimpleMatrix input = testingDatum.getKey();
            SimpleMatrix expectedOutput = testingDatum.getValue();
            //try to calculate the answer
            SimpleMatrix actualOutput = nn.calculate(input);
            if (actualOutput.numCols() == 1) {
                totalCount++;
            }
            else {
                System.err.println("One of the testing results was a full matrix, not a vector as expected");
                continue;
            }
            if (findMaxIndex(expectedOutput) == findMaxIndex(actualOutput)) {
                successCount++;
            }
        }
        double accuracy = ((double) successCount) / ((double) totalCount);
        System.out.println("accuracy = " + accuracy);
        return accuracy;
    }

    static int findMaxIndex(SimpleMatrix vector){
        if(vector.numCols() != 1){
            throw new IllegalArgumentException("The argument was a full matrix, not a vector as expected");
        }
        double maxVal = -1.0;
        int maxIndex = -1;
        for(int i = 0; i < vector.numRows(); i++) {
            double thisVal = vector.get(i, 0);
            if(thisVal > maxVal){
                maxVal = thisVal;
                maxIndex = i;
            }
        }
        return maxIndex;
    }
}
