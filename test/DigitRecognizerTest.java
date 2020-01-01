import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class DigitRecognizerTest {
	@Test
	void main() {
		String[] args = {"load", "multiThreadTest1.nn"};
		DigitRecognizer.main(args);
	}
}