import javafx.util.Pair;
import neuralnetwork.NeuralNetwork;
import org.ejml.simple.SimpleMatrix;
import java.io.*;
import java.util.List;

public class DigitRecognizer {
    private static final double TOLERANCE = 0.001;
    public static void main(String[] args){
        //no args
        if(args.length == 0){
            printUsage();
            return;
        }

        NeuralNetwork nn = null;

        switch(args[0]) {
            case "load":
                if (args.length == 1) {
                    //needs a file name to load from
                    printUsage();
                    return;
                }
                String neuralNetworkFileName = args[1];

                try {
                    System.out.printf("Loading neural network from file %s\n", neuralNetworkFileName);
                    BufferedReader reader = new BufferedReader(new FileReader(new File(neuralNetworkFileName)));
                    //read the stuff in the file
                    StringBuilder stringifiedNN = new StringBuilder();
                    try {
                        while (reader.ready()) {
                            stringifiedNN.append(reader.readLine());
                            stringifiedNN.append('\n');
                        }
                        reader.close();
                    } catch (IOException e) {
                        e.printStackTrace();
                        System.err.println("Could not properly read file to load NeuralNetwork");
                        return;
                    }
                    //make the neural network
                    nn = NeuralNetwork.deserialize(stringifiedNN.toString());
                    System.out.println("Neural network loaded successfully.");
                } catch (FileNotFoundException e) {
                    //e.printStackTrace();
                    System.err.println("File could not be found to load the neural network.");
                }
                break;
            case "new":
                if (args.length == 1) {
                    //needs a file name to save to
                    printUsage();
                    return;
                }
                String fileNameToSave = args[1];

                //load training data
                System.out.println("Loading training data...");
                List<Pair<SimpleMatrix, SimpleMatrix>> trainingData = loadTrainingData();
                if (trainingData == null) {
                    System.err.println("Training data not loaded properly; aborting construction of neural network");
                    return;
                }

                //save the neural network to a file
                try {
                    //construct and train the network
                    System.out.println("Training the neural network...");
                    //nn = new NeuralNetwork((28*28), 16, MNIST_FileReader.NUMBER_OF_LABEL_TYPES, 2, 0.00015);
                    nn = new NeuralNetwork((28 * 28), 16, MNIST_FileReader.NUMBER_OF_LABEL_TYPES, 2, TOLERANCE);
                    nn.train(trainingData);
                    //write the neural network to the file
                    BufferedWriter writer = new BufferedWriter(new FileWriter(new File(fileNameToSave)));
                    writer.write(nn.serialize());
                    writer.close();
                    System.out.printf("Neural network constructed and saved to file %s\n", fileNameToSave);
                } catch (IOException e) {
                    e.printStackTrace();
                    System.err.println("Couldn't properly write to a file to save the neural network.");
                }
                break;
            case "test":
                System.out.println("Running a simple test for easier debugging");
                SimpleTester tester = new SimpleTester();
                tester.run();
                return;
            default:
                printUsage();
                return;
        }

        if(nn == null){
            System.err.println("No neural network constructed to run tests.");
            return;
        }

        //run test data
        System.out.println("Loading testing data...");
        //load testing data
        List<Pair<SimpleMatrix, SimpleMatrix>> testingData = loadTestData();
        if(testingData == null){
            System.err.println("No testing data loaded to run tests.");
            return;
        }
        System.out.println("Run some tests...");
        NeuralNetwork.runTests(testingData, nn);
    }

    private static List<Pair<SimpleMatrix, SimpleMatrix>> loadTrainingData(){
        MNIST_FileReader reader = new MNIST_FileReader("mnist/training/train-images.idx3-ubyte", "mnist/training/train-labels.idx1-ubyte");
        return reader.readFiles();
    }

    private static List<Pair<SimpleMatrix, SimpleMatrix>> loadTestData(){
        MNIST_FileReader reader = new MNIST_FileReader("mnist/test/t10k-images.idx3-ubyte", "mnist/test/t10k-labels.idx1-ubyte");
        return reader.readFiles();
    }

    private static void printUsage(){
        System.out.println("Please provide command-line arguments in one of the following ways:");
        System.out.println("new [filenameToCreate]");
        System.out.println("load [filenameToLoad]");
    }
}
