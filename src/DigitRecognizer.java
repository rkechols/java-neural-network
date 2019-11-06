import javafx.util.Pair;
import neuralnetwork.NeuralNetwork;
import org.ejml.simple.SimpleMatrix;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public class DigitRecognizer {
    private static final Random rand = new Random();
    public static void main(String[] args){
        NeuralNetwork nn = new NeuralNetwork((28*28), 16, 11, 2, 0.0001);

        SimpleMatrix sampleInput = SimpleMatrix.random((28*28), 1, 0.0, 1.0, rand);
        double[][] outputArray = {{1.0},{0.0},{0.0},{0.0},{0.0},{0.0},{0.0},{0.0},{0.0},{0.0},{0.0}};
        SimpleMatrix sampleOutput = new SimpleMatrix(outputArray);
        Pair<SimpleMatrix, SimpleMatrix> samplePair = new Pair<>(sampleInput, sampleOutput);
        List<Pair<SimpleMatrix, SimpleMatrix>> sampleTrainingData = new ArrayList<>(1);
        sampleTrainingData.add(samplePair);

        nn.train(sampleTrainingData);

        SimpleMatrix answer = nn.calculate(sampleInput);
        if(answer.numCols() != 1){
            System.err.println("The result of the calculation was a full matrix, not a vector as expected");
            return;
        }
        double maxVal = -1.0;
        int maxIndex = -1;
        for(int i = 0; i < answer.numRows(); i++) {
            double thisVal = answer.get(i, 0);
            if(thisVal > maxVal){
                maxVal = thisVal;
                maxIndex = i;
            }
        }
        System.out.println("maxIndex = " + maxIndex);
    }
}
