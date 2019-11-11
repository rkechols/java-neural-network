import javafx.util.Pair;
import neuralnetwork.NeuralNetwork;
import org.ejml.simple.SimpleMatrix;
import java.util.List;
import java.util.Random;

public class DigitRecognizer {
    private static final Random rand = new Random();
    public static void main(String[] args){
        List<Pair<SimpleMatrix, SimpleMatrix>> trainingData = loadTrainingData();
        if(trainingData == null){
            System.err.println("Training data not loaded properly; aborting construction of neural network");
            return;
        }
        NeuralNetwork nn = new NeuralNetwork((28*28), 16, MNIST_FileReader.NUMBER_OF_LABEL_TYPES, 2, 0.0001);
        nn.train(trainingData);

        SimpleMatrix sampleInput = SimpleMatrix.random((28*28), 1, 0.0, 1.0, rand);
        SimpleMatrix sampleAnswer = nn.calculate(sampleInput);
        if(sampleAnswer.numCols() != 1){
            System.err.println("The result of the calculation was a full matrix, not a vector as expected");
            return;
        }
        double maxVal = -1.0;
        int maxIndex = -1;
        for(int i = 0; i < sampleAnswer.numRows(); i++) {
            double thisVal = sampleAnswer.get(i, 0);
            if(thisVal > maxVal){
                maxVal = thisVal;
                maxIndex = i;
            }
        }
        System.out.println("maxIndex = " + maxIndex);
    }

    private static List<Pair<SimpleMatrix, SimpleMatrix>> loadTrainingData(){
        MNIST_FileReader reader = new MNIST_FileReader("mnist/training/train-images.idx3-ubyte", "mnist/training/train-labels.idx1-ubyte");
        return reader.readFiles();
    }

    private static List<Pair<SimpleMatrix, SimpleMatrix>> loadTestData(){
        //TODO
        return null;
    }

    private static double runTests(List<Pair<SimpleMatrix, SimpleMatrix>> testData){
        //TODO
        return 0.0;
    }
}
