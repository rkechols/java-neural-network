public class InterruptExperiment {
	private static boolean saved = false;
	public static void main(String[] args){
		System.out.println("Before everything");

		Runtime.getRuntime().addShutdownHook(new Thread() {
			/** This handler will be called on Control-C pressed */
			@Override
			public void run() {
				if(saved){
					System.out.println("Already saved, don't save again");
				}
				else {
					System.out.println("Save before crash");
					saved = true;
				}
			}
		});


		// Here we enter wait state until control-c will be pressed
		System.out.println("Start of heavy thinking");
		int count = 0;
		while(count != 3){
			count++;
			count++;
		}

		System.out.println("Natural end of the program"); //DOES NOT HAPPEN
		System.out.println("Saving naturally...");
		saved = true;
	}
}
