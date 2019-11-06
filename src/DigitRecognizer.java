import javafx.util.Pair;
import neuralnetwork.NeuralNetwork;
import org.ejml.simple.SimpleMatrix;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public class DigitRecognizer {
    private static final Random rand = new Random();
    public static void main(String[] args){
        NeuralNetwork nn = new NeuralNetwork((28*28), 16, 11, 2);

        SimpleMatrix sampleInput = SimpleMatrix.random((28*28), 1, 0.0, 1.0, rand);
        double[][] outputArray = {{1.0},{0.0},{0.0},{0.0},{0.0},{0.0},{0.0},{0.0},{0.0},{0.0},{0.0}};
        SimpleMatrix sampleOutput = new SimpleMatrix(outputArray);
        Pair<SimpleMatrix, SimpleMatrix> samplePair = new Pair<>(sampleInput, sampleOutput);
        List<Pair<SimpleMatrix, SimpleMatrix>> sampleTrainingData = new ArrayList<>(1);
        sampleTrainingData.add(samplePair);

        nn.train(sampleTrainingData);

        System.out.println("break");
    }
}
