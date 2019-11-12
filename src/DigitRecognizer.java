import com.google.gson.Gson;
import javafx.util.Pair;
import neuralnetwork.NeuralNetwork;
import org.ejml.simple.SimpleMatrix;
import java.io.*;
import java.util.List;
import java.util.Random;

public class DigitRecognizer {
    private static final Random rand = new Random();
    public static void main(String[] args){
        //no args
        if(args.length == 0){
            System.out.println("PRINT USAGE");
            return;
        }

        NeuralNetwork nn = null;

        if(args[0].equals("load")){
            if(args.length == 1){
                //needs a file name to load from
                System.out.println("PRINT USAGE");
                return;
            }
            String neuralNetworkFileName = args[1];

            try {
                BufferedReader reader = new BufferedReader(new FileReader(new File(neuralNetworkFileName)));
                //read the stuff in the file
                StringBuilder stringifiedNN = new StringBuilder();
                try {
                    while(reader.ready()){
                        stringifiedNN.append(reader.readLine());
                        stringifiedNN.append('\n');
                    }
                    reader.close();
                }
                catch (IOException e) {
                    e.printStackTrace();
                    System.err.println("Could not properly read file to load NeuralNetwork");
                    return;
                }
                Gson gson = new Gson();
                //make the neural network
                nn = gson.fromJson(stringifiedNN.toString(), NeuralNetwork.class);
            }
            catch (FileNotFoundException e) {
                e.printStackTrace();
                System.err.println("File could not be found to load the neural network.");
            }
        }
        else if(args[0].equals("new")){
            if(args.length == 1){
                //needs a file name to save to
                System.out.println("PRINT USAGE");
                return;
            }
            String fileNameToSave = args[1];

            //load training data
            List<Pair<SimpleMatrix, SimpleMatrix>> trainingData = loadTrainingData();
            if(trainingData == null){
                System.err.println("Training data not loaded properly; aborting construction of neural network");
                return;
            }

            //save the neural network to a file
            try {
                BufferedWriter writer = new BufferedWriter(new FileWriter(new File(fileNameToSave)));
                //construct and train the network
                nn = new NeuralNetwork((28*28), 16, MNIST_FileReader.NUMBER_OF_LABEL_TYPES, 2, 0.0001);
                nn.train(trainingData);
                //write the neural network to the file
                writer.write(nn.serialize());
                writer.close();
            }
            catch (IOException e) {
                e.printStackTrace();
                System.err.println("Couldn't properly write to a file to save the neural network.");
            }
        }
        else{
            System.out.println("PRINT USAGE");
            return;
        }

        if(nn == null){
            System.err.println("No neural network constructed to run tests.");
            return;
        }

        //run test data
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
