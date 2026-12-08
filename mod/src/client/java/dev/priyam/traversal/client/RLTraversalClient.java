package dev.priyam.traversal.client;

import dev.priyam.traversal.RLTraversal;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.minecraft.client.player.KeyboardInput;
import net.minecraft.world.entity.player.Input;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class RLTraversalClient implements ClientModInitializer {

	public static final Logger LOGGER = RLTraversal.LOGGER;
	public long tickCount = 0;

	@Override
	public void onInitializeClient() {
		// This entrypoint is suitable for setting up client-specific logic, such as rendering.
		LOGGER.info("Hello fabric from client!");

		ClientTickEvents.START_CLIENT_TICK.register(client -> {
			// null check to wait until player is generated
			// so we don't try to attach in menu screen or similar when there's no player
			if (client.player != null) {

				// replace default KeyboardInput with PolicyInput
				if (client.player.input instanceof KeyboardInput) {
					// currently standard game input, not our overriden one
					//	-> likely KeyboardInput
					// so attach a new "dummy" PolicyInput that we can control
					client.player.input = new PolicyInput(client.options, Input.EMPTY, true);
				}

				if (this.tickCount % 20 == 0) {
					LOGGER.info("tickCount:{}, pos:{}", this.tickCount, client.player.position());
				}

				// do policy stuff

//				assert client.player.input instanceof PolicyInput;
				((PolicyInput) client.player.input).setPolicyInput(new Input(
						true,
						false,
						false,
						client.options.keyRight.isDown(),
						client.options.keyJump.isDown(),
						false,
						true
				));
			}

			this.tickCount++;


		});
	}
}