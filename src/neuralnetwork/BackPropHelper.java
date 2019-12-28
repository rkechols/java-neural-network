package neuralnetwork;

import org.ejml.simple.SimpleMatrix;
import java.util.ArrayList;
import java.util.List;

public class BackPropHelper extends Thread {
	//members
	private final NeuralNetwork nn;
	NNParameters resultGradientVector = null;
	private final SimpleMatrix input;
	private final SimpleMatrix desiredOutput;
	private final int L;
	private boolean finished = false;

	boolean isFinished(){
		return finished;
	}

	//constructor
	BackPropHelper(NeuralNetwork nn, SimpleMatrix input, SimpleMatrix desiredOutput){
		this.nn = nn;
		this.input = input;
		this.desiredOutput = desiredOutput;
		L = nn.parameters.numberOfLayers;
	}

	@Override
	public void run() {
		//run the input through to get the activation values and weighted sums in each layer
		List<SimpleMatrix> beforeNormalizedZ = new ArrayList<>(L);
		List<SimpleMatrix> activationA = new ArrayList<>(L+1);

		nn.verifyInputVector(input);
		SimpleMatrix runningVector = input;
		activationA.add(runningVector);
		for(int i = 0; i < L; i++) {
			//apply weights and biases
			SimpleMatrix weightsMatrix = nn.parameters.weights.get(i);
			SimpleMatrix biasesVector = nn.parameters.biases.get(i);
			SimpleMatrix temp = weightsMatrix.mult(runningVector).plus(biasesVector);
			beforeNormalizedZ.add(temp);
			runningVector = temp.copy();
			//normalize each value in the resulting vector
			for(int j = 0; j < temp.numRows(); j++) {
				double newVal = NeuralNetwork.normalize(temp.get(j));
				runningVector.set(j, newVal);
			}
			activationA.add(runningVector);
		}
		SimpleMatrix finalResult = runningVector; // = activationA.get(L);

		//calculate the final f'
		SimpleMatrix finalBeforeNormalizedZ = beforeNormalizedZ.get(L-1);
		SimpleMatrix fPrimeL = NeuralNetwork.normalizerDerivitave(finalBeforeNormalizedZ);

		//create a place to store the gradient vector
		NNParameters gradientVector = new NNParameters(nn.parameters.inputSize, nn.parameters.hiddenLayerSize, nn.parameters.outputSize, L);

		//each delta vector roughly corresponds to a z vector
		//calculate the first delta vector
		SimpleMatrix firstDeltaVector = NeuralNetwork.calculateErrorDerivative(finalResult, desiredOutput).elementMult(fPrimeL);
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
			SimpleMatrix thisWeightsMatrix = nn.parameters.weights.get(l+1);
			SimpleMatrix thisBeforeNormalizedZ = beforeNormalizedZ.get(l);
			SimpleMatrix thisActivationA = activationA.get(l);

			SimpleMatrix weightsTransposeByPreviousDelta = thisWeightsMatrix.transpose().mult(currentDelta);
			//calculate the f' vector at this layer
			SimpleMatrix fPrimeVector = NeuralNetwork.normalizerDerivitave(thisBeforeNormalizedZ);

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
		resultGradientVector = gradientVector;
		finished = true;
	}
}
