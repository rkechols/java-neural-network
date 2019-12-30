package neuralnetwork;

import org.ejml.simple.SimpleMatrix;

class BackPropThreadHelper extends Thread {
	//members
	private boolean finished = false;
	private NNParameters resultGradient = null;
	private final NeuralNetwork nn;
	private final SimpleMatrix input;
	private final SimpleMatrix desiredOutput;

	//constructor
	public BackPropThreadHelper(NeuralNetwork nn, SimpleMatrix input, SimpleMatrix desiredOutput) {
		this.nn = nn;
		this.input = input;
		this.desiredOutput = desiredOutput;
	}

	@Override
	public synchronized void start() {
		resultGradient = nn.backPropogateSingle(input, desiredOutput);
		finished = true;
	}

	boolean isFinished(){
		return finished;
	}

	NNParameters getResultGradient() {
		return resultGradient;
	}
}
