package dev.priyam.traversal.client;

import net.minecraft.client.Options;
import net.minecraft.client.player.ClientInput;
import net.minecraft.world.entity.player.Input;
import net.minecraft.world.phys.Vec2;

public class PolicyInput extends ClientInput{
    private final Options options;
    private Input policyInput;
    private boolean policyModeEnabled; // True = policy is giving input, False = normal behavior

    public PolicyInput(final Options options, Input policyInput, boolean policyModeEnabled) {
        this.options = options;
        this.policyInput = policyInput;
        this.policyModeEnabled = policyModeEnabled;
    }

    private static float calculateImpulse(final boolean positive, final boolean negative) {
        if (positive == negative) {
            return 0.0F;
        } else {
            return positive ? 1.0F : -1.0F;
        }
    }

    public void setPolicyInput(Input policyInput) {
        this.policyInput = policyInput;
    }

    public Input getPolicyInput() {
        return policyInput;
    }

    public void setPolicyModeEnabled(boolean policyModeEnabled) {
        this.policyModeEnabled = policyModeEnabled;
    }

    public boolean getPolicyModeEnabled() {
        return policyModeEnabled;
    }

    @Override
    public void tick() {
        if (policyModeEnabled) {
            this.keyPresses = this.policyInput;
        } else {
            this.keyPresses = new Input(
                    this.options.keyUp.isDown(),
                    this.options.keyDown.isDown(),
                    this.options.keyLeft.isDown(),
                    this.options.keyRight.isDown(),
                    this.options.keyJump.isDown(),
                    this.options.keyShift.isDown(),
                    this.options.keySprint.isDown()
            );
        }

        float forwardImpulse = calculateImpulse(this.keyPresses.forward(), this.keyPresses.backward());
        float leftImpulse = calculateImpulse(this.keyPresses.left(), this.keyPresses.right());
        this.moveVector = new Vec2(leftImpulse, forwardImpulse).normalized();
    }

}