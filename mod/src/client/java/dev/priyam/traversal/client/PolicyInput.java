package dev.priyam.traversal.client;

import net.minecraft.client.Options;
import net.minecraft.client.player.ClientInput;
import net.minecraft.world.entity.player.Input;
import net.minecraft.world.phys.Vec2;

public class PolicyInput extends ClientInput{
    private final Options options;

    public PolicyInput(final Options options) {
        this.options = options;
    }

    private static float calculateImpulse(final boolean positive, final boolean negative) {
        if (positive == negative) {
            return 0.0F;
        } else {
            return positive ? 1.0F : -1.0F;
        }
    }

    @Override
    public void tick() {
        this.keyPresses = new Input(
                true,
                this.options.keyDown.isDown(),
                this.options.keyLeft.isDown(),
                this.options.keyRight.isDown(),
                true,
                this.options.keyShift.isDown(),
                true
        );
        float forwardImpulse = calculateImpulse(this.keyPresses.forward(), this.keyPresses.backward());
        float leftImpulse = calculateImpulse(this.keyPresses.left(), this.keyPresses.right());
        this.moveVector = new Vec2(leftImpulse, forwardImpulse).normalized();
    }

}